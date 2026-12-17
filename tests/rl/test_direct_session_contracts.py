"""Public direct Runner and Bridge contracts with real SessionServer/Store.

Only the external model HTTP endpoint is substituted; all Ray tasks use CPU.
"""

import asyncio
import json

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from mini_agent import (
    HarnessLimits,
    HarnessSpec,
    ModelSettings,
    SequenceLimits,
    WorkerRequest,
)
from mini_agent.bridge import SessionBridge
from test_session_finish_integration import (  # noqa: F401
    ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS,
    RolloutController,
    RolloutEngine,
    RolloutServerProcess,
    RolloutTopology,
    RolloutWorkerInitResult,
    RolloutWorkerRegistry,
    controller_for,
    cpu_ray_and_tokenizer,
    get_store,
    session_actor,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams
from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoopConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TaskInput, Trial, TrialConfig, TrialResult


def model_reply():
    return {
        "id": "external-model-id",
        "model": "test",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
                "output_ids": [2],
                "output_token_logprobs": [[-0.25, 2]],
            }
        ],
    }


class DirectRunner(Trial):
    """A minimal real extension using the documented direct-session
    contract."""

    def __init__(self, cfg, ctx):
        super().__init__(cfg, ctx)
        self.selection = cfg.selection

    async def run(self):
        task, ctx = self.ctx.task, self.ctx
        messages = [{"role": "user", "content": task.instruction}]
        request_ids = []
        turns = 3 if self.selection == "rollback" else 1
        async with ClientSession(trust_env=False) as client:
            for turn in range(turns):
                response = await client.post(
                    ctx.model.url + "/v1/chat/completions",
                    json={
                        "model": ctx.model.name,
                        "session_id": ctx.session_id,
                        "messages": messages,
                        "max_tokens": 8,
                    },
                )
                assert response.status == 200, await response.text()
                reply = await response.json()
                request_ids.append(reply["id"])
                if turn == 0 and turns == 3:
                    messages.extend([reply["choices"][0]["message"], {"role": "user", "content": "continue"}])
                if turn == 1:
                    messages.append({"role": "user", "content": "format feedback"})
        ids = None if self.selection == "server" else [] if self.selection == "empty" else request_ids
        return TrialResult(1.0, observed_request_ids=ids)


class DirectRunnerConfig(TrialConfig):
    selection: str = "server"

    def build(self, ctx):
        return DirectRunner(self, ctx)


@pytest.mark.parametrize("observability", [False, True])
@pytest.mark.parametrize("selection", ["server", "empty", "explicit", "rollback"])
def test_direct_session_contract(cpu_ray_and_tokenizer, tmp_path, observability, selection):  # noqa: F811
    async def scenario():
        calls = []

        async def backend(request):
            calls.append(await request.json())
            reply = model_reply()
            if selection == "rollback":
                turn = len(calls)
                choice = reply["choices"][0]
                choice["message"]["content"] = ("ok", "bad", "retry")[turn - 1]
                choice["output_ids"] = [2] * turn
                choice["output_token_logprobs"] = [[-0.25, 2]] * turn
            return web.json_response(reply)

        tokenizer_path = cpu_ray_and_tokenizer
        if selection == "rollback":
            # Like a template dropping historical reasoning after a correction,
            # re-render the prompt onto a separate Trie path on the retry.
            tokenizer = PreTrainedTokenizerFast.from_pretrained(cpu_ray_and_tokenizer)
            tokenizer.chat_template = (
                "{% if 'format feedback' in (messages | map(attribute='content') | list) %}"
                "rewritten{% endif %}" + tokenizer.chat_template
            )
            tokenizer_path = str(tmp_path / "rewriting-tokenizer")
            tokenizer.save_pretrained(tokenizer_path)
        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), tokenizer_path) as (server, url),
        ):
            _, worker = controller_for(server, url)
            await worker.get_session_server.remote()

            @ray.remote(num_cpus=0, num_gpus=0, concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS)
            class Controller(RolloutController):
                def __init__(self):
                    process = RolloutServerProcess(0, (0,), (0,))
                    self.registry = RolloutWorkerRegistry(
                        rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),))
                    )
                    self.registry.register_started_servers(
                        init_results=[RolloutWorkerInitResult(0, "external-model", url, session_server=server)],
                        workers_by_rank=[worker],
                    )
                    self.proxy_manager = None

            controller = Controller.remote()
            try:
                # Actor import/startup is fixture setup, outside the Attempt budget.
                await controller.retire_route_sessions.remote([])
                config = TrialAgentLoopConfig(
                    hf_checkpoint=tokenizer_path,
                    trial_cfg=DirectRunnerConfig(selection=selection),
                    enable_last_assistant_rollback=selection == "rollback",
                    model_name="test",
                    model_url=url,
                    work_dir=tmp_path,
                    limits=SequenceLimits(4096, 4096, 100),
                    budgets=Budgets(attempt=20, request=5),
                    sample_params=SampleParams(max_tokens=8),
                    observability=observability,
                )
                loop = config.build(controller)
                task = TaskInput(("review", "direct"), "hi", {})
                state = RolloutState(
                    group_id=1,
                    rollout_id=0,
                    session_id=91,
                    message=[{"role": "user", "content": "hi"}],
                    extra_fields={"task": task.to_dict()},
                )
                parts = await loop.generate_sample(state)
                assert len(parts) == 1
                result = parts[0]
                assert result.reward == (None if selection == "empty" else {"score": 1.0})
                assert len(calls) == (3 if selection == "rollback" else 1)
                if observability and selection != "empty":
                    events = [
                        json.loads(line)
                        for p in (tmp_path / "observability").glob("events.*.jsonl")
                        for line in p.read_text().splitlines()
                    ]
                    exported = next(e["data"] for e in events if e["event"] == "trace_exported")
                    assert (exported["observed_request_ids"] is None) == (selection == "server")
                    assert exported["request_ids"]
                    if selection == "rollback":
                        root, bad, retry = exported["observed_request_ids"]
                        assert exported["request_ids"] == [retry]
                        stats = {
                            "observed_generated_tokens": 6,
                            "supervised_tokens": 3,
                            "dropped_generated_tokens": 3,
                            "rollback_dropped_tokens": 2,
                            "unpromoted_ancestor_tokens": 1,
                            "rollback_dropped_request_ids": [bad],
                            "unpromoted_ancestor_request_ids": [root],
                            "supervision_retention_ratio": 0.5,
                        }
                    else:
                        stats = {
                            "observed_generated_tokens": 1,
                            "supervised_tokens": 1,
                            "dropped_generated_tokens": 0,
                            "rollback_dropped_tokens": 0,
                            "unpromoted_ancestor_tokens": 0,
                            "rollback_dropped_request_ids": [],
                            "unpromoted_ancestor_request_ids": [],
                            "supervision_retention_ratio": 1.0,
                        }
                    assert {key: exported[key] for key in stats} == stats
                    assert result.train_meta.supervised_tokens == stats["supervised_tokens"]
                    assert stats.keys().isdisjoint(result.extra_fields)
                gate = await server.request_status.remote()
                sessions = await get_store().list_sessions.remote()
                assert gate["active"] == [] and "91" not in sessions
            finally:
                ray.kill(controller, no_restart=True)
                ray.kill(worker, no_restart=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("inline_system", [False, True])
def test_native_inline_system_matches_model_policy_and_trace(cpu_ray_and_tokenizer, tmp_path, inline_system):  # noqa: F811
    vocabulary = {
        "<unk>": 0,
        "<eos>": 1,
        "ok": 2,
        "system": 3,
        "user": 4,
        "assistant": 5,
        "RULE": 6,
        "LATE": 7,
        "ASK": 8,
    }
    raw_tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    raw_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        unk_token="<unk>",
        eos_token="<eos>",
    )
    # Qwen rejects system turns after the first message. Other templates render
    # them in place; preserve that distinction as LMDeploy's native route does.
    tokenizer.chat_template = (
        "{% for m in messages %}"
        + (
            "{% if m['role'] == 'system' and not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif %}"
            if not inline_system
            else ""
        )
        + "<{{m['role']}}>{{m['content'] or ''}}{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    tokenizer.save_pretrained(tmp_path)

    async def scenario():
        calls = []

        async def backend(request):
            calls.append(await request.json())
            return web.json_response(
                {
                    "id": "external",
                    "type": "message",
                    "role": "assistant",
                    "model": "test",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                    "output_ids": [2],
                    "output_token_logprobs": [[-0.25, 2]],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/messages", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), str(tmp_path)) as (server, url),
            ClientSession(trust_env=False) as client,
        ):
            sid = "inline-system"
            # Minimal form of the captured real Claude CLI request: top-level
            # system blocks plus an inline system message after the user turn.
            body = {
                "model": "test",
                "session_id": sid,
                "max_tokens": 8,
                "system": [{"type": "text", "text": "RULE "}],
                "messages": [
                    {"role": "user", "content": "ASK"},
                    {"role": "system", "content": [{"type": "text", "text": "LATE "}]},
                ],
            }
            request_ids = []
            for _ in range(2):
                response = await client.post(url + "/v1/messages", json=body)
                payload = await response.json()
                assert response.status == 200, payload
                request_ids.append(payload["id"])
                expected = (
                    [{"role": "system", "content": "RULE "}, *body["messages"]]
                    if inline_system
                    else [{"role": "system", "content": "RULE LATE "}, body["messages"][0], *body["messages"][2:]]
                )
                # The inline block in this expectation is native content; use a
                # plain text message as the model-template contract requires.
                if inline_system:
                    expected[2] = {"role": "system", "content": "LATE "}
                prompt = tokenizer.apply_chat_template(expected, tokenize=False, add_generation_prompt=True)
                assert calls[-1]["input_ids"] == tokenizer.encode(prompt, add_special_tokens=False)
                body["messages"] += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "ASK"}]
            await server.finish_agent_session.remote(sid, 5)
            exported = await get_store().export_session.remote(sid, request_ids)
            assert exported[0]["request_ids"] == request_ids
            assert [label for label in exported[0]["labels"] if label != -100] == [2, 2]
            assert [
                value for value, label in zip(exported[0]["logprobs"], exported[0]["labels"]) if label != -100
            ] == [
                -0.25,
                -0.25,
            ]
            await get_store().release_sessions.remote([sid])

    asyncio.run(scenario())


@pytest.mark.parametrize("protocol", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize("thinking", [False, True])
def test_template_reaches_real_input_tokens(cpu_ray_and_tokenizer, tmp_path, protocol, thinking):  # noqa: F811
    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "ok": 2, "THINK": 3, "PLAIN": 4}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>")
    tokenizer.chat_template = (
        "{{ 'PLAIN' if enable_thinking is defined and not enable_thinking else 'THINK' }} "
        "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] or '' }}{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    tokenizer.save_pretrained(tmp_path)

    async def scenario():
        calls = []

        async def backend(request):
            calls.append(await request.json())
            if protocol != "anthropic":
                return web.json_response(model_reply())
            return web.json_response(
                {
                    "id": "external-model-id",
                    "type": "message",
                    "role": "assistant",
                    "model": "test",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                    "output_ids": [2],
                    "output_token_logprobs": [[-0.25, 2]],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/messages" if protocol == "anthropic" else "/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), str(tmp_path)) as (server, url),
        ):
            sid = "review-template-" + protocol
            req = WorkerRequest(
                str(tmp_path),
                "hi",
                HarnessSpec("mini_swe"),
                ModelSettings(
                    url, sid, "test", {}, SequenceLimits(4096, 4096, 100), template={"enable_thinking": thinking}
                ),
                HarnessLimits(30, 5),
            )
            messages = [{"role": "user", "content": "hi"}]
            async with SessionBridge(req, protocol) as bridge:
                for turn in range(2):
                    body = {"messages": messages} if protocol != "responses" else {"input": messages}
                    if protocol == "anthropic":
                        body["thinking"] = {"type": "disabled" if thinking else "enabled"}
                    else:
                        body["chat_template_kwargs"] = {"enable_thinking": not thinking}
                    response = await bridge.generate(body)
                    assert isinstance(response, dict), response
                    messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "hi"}]
                ids = list(bridge.observed_request_ids)
            await server.finish_agent_session.remote(sid, 5)
            exported = await get_store().export_session.remote(sid, ids)
            expected = 3 if thinking else 4
            assert [c["input_ids"][0] for c in calls] == [expected, expected]
            assert exported[0]["input_ids"][0] == expected
            assert [v for v, label in zip(exported[0]["logprobs"], exported[0]["labels"]) if label != -100] == [
                -0.25,
                -0.25,
            ]
            assert exported[0]["request_ids"] == ids
            if protocol == "anthropic":
                assert calls[0]["thinking"]["type"] == ("enabled" if thinking else "disabled")
                assert "chat_template_kwargs" not in calls[0]
            await get_store().release_sessions.remote([sid])

    asyncio.run(scenario())
