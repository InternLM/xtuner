"""SessionForest / ExportPipeline / MessageMatcher 公开行为测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestMessageMatcher（消息等价与白名单边界）
  - test_resolve_matcher_aliases_and_validation
  - test_strict_rejects_key_order_defaults_whitespace_duplicates_and_nan
  - test_strict_accepts_read_only_normalizations
  - test_claude_code_whitelist_pairs_and_read_only
  - test_claude_code_rejects_semantic_and_second_escape_changes
  - test_matcher_reflexivity_verbatim_echo_and_mutation_rejection
- TestSessionForest（只追加事实森林与紧凑前缀匹配）
  - test_turn_node_validates_logprobs_and_builds_unsequenced
  - test_append_monotonic_seq_identical_siblings_and_duplicate_request_id
  - test_max_nodes_phase_and_detach_refs
  - test_template_rendered_defaults_true_and_keeps_false
  - test_match_prefix_plain_multimodal_and_int32_pack
  - test_match_prefix_mismatch_reason_classification
  - test_match_exact_messages_template_args_and_min_seq
  - test_get_turn_tokens_tail_and_unleased_rejection
- TestExportPipeline（四阶段导出、保守回滚、账本与统一 ToolTurn）
  - test_export_session_incomplete_failures_and_provenance_runtime_error
  - test_pick_runs_before_claim_and_rejects_invalid_leaf_sets
  - test_rollback_retracts_unique_replacement_only
  - test_rollback_preserves_ambiguous_siblings_and_echoed_actions
  - test_rollback_conservatively_skips_merged_user_and_tail_insert
  - test_clean_leaf_first_tie_break_selection
  - test_account_ledger_conservation
  - test_tool_turns_and_mask_difference_between_new_and_legacy_exports
  - test_materialize_image_data_and_response_flag
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

from xtuner.v1.rl.rollout.export_pipeline import ExportPipeline, LeafTrace
from xtuner.v1.rl.rollout.message_matcher import (
    ClaudeCodeMessageMatcher,
    StrictMessageMatcher,
    resolve_matcher,
)
from xtuner.v1.rl.rollout.session_forest import (
    PrefixMatch,
    SessionForest,
    SessionPhase,
    TurnNode,
    pack_token_ids,
    unpack_token_ids,
)
from xtuner.v1.rl.tool_protocol import ToolTurn


_PLUGINS_DIR = Path(__file__).resolve().parents[2] / "plugins"


def _import_failure():
    """单测仅传 PYTHONPATH=. 时也能加载仓库内置的 mini_agent 协议包。"""
    if str(_PLUGINS_DIR) not in sys.path:
        sys.path.insert(0, str(_PLUGINS_DIR))
    from mini_agent import Failure

    return Failure


def _tool_call(arguments, *, name="Edit", call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _assistant_with_call(arguments, *, content="", name="Edit", call_id="c1"):
    return {"role": "assistant", "content": content, "tool_calls": [_tool_call(arguments, name=name, call_id=call_id)]}


class TestMessageMatcher:
    """可插拔消息等价协议、Strict 严格边界与 Claude Code 只读白名单。"""

    def test_resolve_matcher_aliases_and_validation(self):
        # 行为：None/"strict" 解析为 Strict，"claude_code" 解析为 ClaudeCode，未知别名 ValueError，自定义对象原样返回。
        assert isinstance(resolve_matcher(None), StrictMessageMatcher)
        assert isinstance(resolve_matcher("strict"), StrictMessageMatcher)
        assert isinstance(resolve_matcher("claude_code"), ClaudeCodeMessageMatcher)
        with pytest.raises(ValueError, match="Unknown message matcher alias"):
            resolve_matcher("unknown")
        custom = StrictMessageMatcher()
        assert resolve_matcher(custom) is custom
        with pytest.raises(TypeError):
            resolve_matcher(object())

    def test_strict_rejects_key_order_defaults_whitespace_duplicates_and_nan(self):
        # 行为：Strict 拒绝 JSON 键序翻转、dict/str 顶层键序不一致、Edit 默认值折叠、空白正文折叠、重复键与非有限浮点。
        matcher = StrictMessageMatcher()
        stored_flip = _assistant_with_call('{"a":1,"b":2}')
        incoming_flip = _assistant_with_call('{"b":2,"a":1}')
        assert not matcher.matches(stored_flip, incoming_flip)
        assert not matcher.matches(_assistant_with_call({"a": 1, "b": 2}), _assistant_with_call('{"b":2,"a":1}'))
        assert not matcher.matches(_assistant_with_call('{"replace_all":false}'), _assistant_with_call("{}"))
        assert not matcher.matches({"role": "assistant", "content": "   "}, {"role": "assistant", "content": ""})
        assert not matcher.matches(_assistant_with_call('{"x":1,"x":2}'), _assistant_with_call('{"x":2}'))
        assert not matcher.matches(
            _assistant_with_call({"x": float("inf")}), _assistant_with_call({"x": float("inf")})
        )
        assert not matcher.matches(
            {"role": "user", "content": "a", "reasoning": "r1"},
            {"role": "user", "content": "a", "reasoning": "r2"},
        )

    def test_strict_accepts_read_only_normalizations(self):
        # 行为：Strict 仅规范化 None/""、纯文本块列表（cache_control 透明）、assistant reasoning 忽略与 tool_calls None/[]；
        # 并且不修改任何传入消息或参数字典。
        matcher = StrictMessageMatcher()
        stored = {"role": "user", "content": None, "name": "n", "tool_call_id": None}
        incoming = {"role": "user", "content": ""}
        assert not matcher.matches(stored, incoming)  # name 必须相等

        stored_named = {"role": "user", "content": None, "name": "n"}
        incoming_named = {"role": "user", "content": "", "name": "n"}
        assert matcher.matches(stored_named, incoming_named)

        block = {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
        assert matcher.matches(
            {"role": "user", "content": [block]},
            {"role": "user", "content": "hello"},
        )
        assert matcher.matches(
            {"role": "assistant", "content": "x", "reasoning_content": "think", "reasoning": "more"},
            {"role": "assistant", "content": "x"},
        )
        assert matcher.matches(
            {"role": "assistant", "content": "", "tool_calls": None},
            {"role": "assistant", "content": None, "tool_calls": []},
        )
        # tools=None 与 tools=[] 按模板 `{% if tools %}` 语义等价为空工具集
        assert matcher.tools_equal(None, [])
        assert matcher.tools_equal([], None)
        assert matcher.tools_equal(None, None)
        assert matcher.tools_equal([], [])
        assert not matcher.tools_equal(None, [{"name": "Agent"}])
        assert ClaudeCodeMessageMatcher().tools_equal(None, [])
        # dict 与 str 混用时严格单层解析，要求值相等且顶层键序一致
        stored_call = _assistant_with_call({"a": 1, "b": 2})
        incoming_call = _assistant_with_call('{"a":1,"b":2}')
        before = copy.deepcopy((stored_call, incoming_call))
        assert matcher.matches(stored_call, incoming_call)
        assert (stored_call, incoming_call) == before

        claude = ClaudeCodeMessageMatcher()
        edit_args = {"file_path": "a.py", "old_string": "x", "new_string": "y"}
        edit_msg = _assistant_with_call(edit_args)
        edit_before = copy.deepcopy(edit_msg)
        assert claude.matches(edit_msg, _assistant_with_call({**edit_args, "replace_all": False}))
        assert edit_msg == edit_before

    def test_claude_code_whitelist_pairs_and_read_only(self):
        # 行为：ClaudeCode 放行键序重排、单层 JSON Unicode 转义、Edit.replace_all=False 默认值折叠与助手纯空白正文；
        # 且只读比较不修改入参。
        matcher = ClaudeCodeMessageMatcher()
        raw_a = '{"a": 1, "b": {"x": 2}}'
        raw_b = '{"b": {"x": 2}, "a": 1}'
        msg_a, msg_b = _assistant_with_call(raw_a), _assistant_with_call(raw_b)
        before = copy.deepcopy((msg_a, msg_b))
        assert matcher.matches(msg_a, msg_b)
        assert (msg_a, msg_b) == before

        # 单层 json.loads 等价转义：\u00e9 与 é、代理对与 emoji 放行
        assert matcher.matches(
            _assistant_with_call(r'{"path": "/tmp/\u00e9.txt"}'),
            _assistant_with_call('{"path": "/tmp/é.txt"}'),
        )
        assert matcher.matches(
            _assistant_with_call(r'{"text": "\ud83d\ude00"}'),
            _assistant_with_call('{"text": "😀"}'),
        )
        # Edit.replace_all=False 与省略等价
        base = '{"file_path":"a.py","old_string":"x","new_string":"y"}'
        with_false = '{"file_path":"a.py","old_string":"x","new_string":"y","replace_all":false}'
        assert matcher.matches(_assistant_with_call(base), _assistant_with_call(with_false))
        # 助手纯空白正文与空正文等价（非 assistant 空白保留语义）
        assert matcher.matches(
            {"role": "assistant", "content": "   "},
            {"role": "assistant", "content": ""},
        )
        assert not matcher.matches(
            {"role": "user", "content": "   "},
            {"role": "user", "content": ""},
        )

    def test_claude_code_rejects_semantic_and_second_escape_changes(self):
        # 行为：ClaudeCode 对 replace_all=True、重复键、Bash 删 cd、空白增删、非有限浮点与内层字面量二次转义一律返回 False。
        matcher = ClaudeCodeMessageMatcher()
        base = '{"file_path":"a.py","old_string":"x","new_string":"y"}'
        with_true = '{"file_path":"a.py","old_string":"x","new_string":"y","replace_all":true}'
        assert not matcher.matches(_assistant_with_call(base), _assistant_with_call(with_true))
        assert not matcher.matches(_assistant_with_call('{"x":1,"x":2}'), _assistant_with_call('{"x":2}'))
        assert not matcher.matches(_assistant_with_call('{"x":1,"x":1}'), _assistant_with_call('{"x":1}'))
        assert not matcher.matches(
            _assistant_with_call('{"command":"cd /tmp && ls"}', name="Bash"),
            _assistant_with_call('{"command":"ls"}', name="Bash"),
        )
        assert not matcher.matches(
            _assistant_with_call('{"command":"ls"}', name="Bash"),
            _assistant_with_call('{"command":"ls "}', name="Bash"),
        )
        assert not matcher.matches(
            _assistant_with_call('{"a": {"x": 1, "x": 2}}'), _assistant_with_call('{"a": {"x": 2}}')
        )
        assert not matcher.matches(
            _assistant_with_call('{"x": 1e999,"y": 1}'), _assistant_with_call('{"y": 1, "x": 1e999}')
        )
        # 内层字面量二次转义：JSON 中 \\u 解码为字面量反斜杠序列，绝不与已解码的 emoji/é 等价
        assert not matcher.matches(
            _assistant_with_call(r'{"text": "\\ud83d\\ude00"}'),
            _assistant_with_call('{"text": "😀"}'),
        )
        assert not matcher.matches(
            _assistant_with_call(r'{"text": "\\u00e9"}'),
            _assistant_with_call('{"text": "é"}'),
        )

    def test_matcher_reflexivity_verbatim_echo_and_mutation_rejection(self):
        # 行为：Strict 与 ClaudeCode 对逐字相同回显（含重复键/非有限常量）均满足自反性返回 True；
        # 折叠、重排重复键或改动 NaN/Infinity 仍严格拒收返回 False。
        duplicate = '{"x":1,"x":2}'
        nan_args = '{"x":NaN}'
        inf_args = '{"x": 1e999}'
        for matcher in (StrictMessageMatcher(), ClaudeCodeMessageMatcher()):
            assert matcher.matches(_assistant_with_call(duplicate), _assistant_with_call(duplicate))
            assert matcher.matches(_assistant_with_call(nan_args), _assistant_with_call(nan_args))
            assert matcher.matches(_assistant_with_call(inf_args), _assistant_with_call(inf_args))
            assert not matcher.matches(_assistant_with_call(duplicate), _assistant_with_call('{"x":2}'))
            assert not matcher.matches(_assistant_with_call(duplicate), _assistant_with_call('{"x":2,"x":1}'))
            assert not matcher.matches(
                _assistant_with_call('{"x":NaN,"y":1}'), _assistant_with_call('{"y":1,"x":NaN}')
            )
            assert not matcher.matches(_assistant_with_call(nan_args), _assistant_with_call({"x": float("nan")}))
            assert not matcher.matches(
                _assistant_with_call('{"x":Infinity}'), _assistant_with_call('{"x":Infinity,"y":1}')
            )
            assert not matcher.matches(_assistant_with_call(inf_args), _assistant_with_call({"x": float("inf")}))


def _node(**overrides):
    values = dict(
        request_id="r",
        parent_seq=None,
        model_step=0,
        prompt_delta_ids=(1,),
        completion_ids=(2,),
        completion_logprobs=None,
        expert_ref=None,
        expert_layout=None,
        routed_experts_shared=True,
        delta_messages=(
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "reply"},
        ),
        tools=None,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason="stop",
        tool_call_count=0,
        shared_stop_text="",
        committed_at=0.0,
        multimodal_prefix_eligible=False,
    )
    values.update(overrides)
    if values["completion_logprobs"] is None:
        values["completion_logprobs"] = tuple(-0.1 for _ in values["completion_ids"])
    return TurnNode.build_unsequenced(**values)


def _append(forest, **overrides):
    return forest.append_node(_node(**overrides))


class TestSessionForest:
    """只追加事实森林、逻辑序 seq、紧凑前缀匹配与租约轮反查。"""

    def test_turn_node_validates_logprobs_and_builds_unsequenced(self):
        # 行为：TurnNode 构造期拒绝 logprobs 长度失配与非有限值，build_unsequenced seq=-1 且 total_tokens 统计增量。
        node = _node(prompt_delta_ids=(1, 2), completion_ids=(3, 4))
        assert node.seq == -1
        assert node.total_tokens == 4
        with pytest.raises(ValueError, match="length mismatch"):
            _node(completion_ids=(3,), completion_logprobs=(-0.1, -0.2))
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="finite floats"):
                _node(completion_ids=(3,), completion_logprobs=(bad,))

    def test_append_monotonic_seq_identical_siblings_and_duplicate_request_id(self):
        # 行为：append 单调赋 seq；同父同全文独立请求（含 0-token 空轮）共存为兄弟；重复 request_id 与未知父节点拒写。
        forest = SessionForest("s")
        root = _append(forest, request_id="r0")
        assert root == 0
        first = _append(
            forest,
            request_id="r1",
            parent_seq=root,
            completion_ids=(3,),
            delta_messages=(
                {"role": "user", "content": "same"},
                {"role": "assistant", "content": "same"},
            ),
        )
        second = _append(
            forest,
            request_id="r2",
            parent_seq=root,
            completion_ids=(),
            delta_messages=(
                {"role": "user", "content": "same"},
                {"role": "assistant", "content": "same"},
            ),
        )
        assert (root, first, second) == (0, 1, 2)
        assert [node.seq for node in forest.path_to(first)] == [root, first]
        assert [node.seq for node in forest.path_to(second)] == [root, second]
        with pytest.raises(ValueError, match="Duplicate request_id=r1"):
            _append(forest, request_id="r1", parent_seq=root)
        with pytest.raises(ValueError, match="Unknown parent_seq=99"):
            _append(forest, request_id="r3", parent_seq=99)

    def test_max_nodes_phase_and_detach_refs(self):
        # 行为：超过 max_nodes、非 ACTIVE 写入均报错；detach_all_refs 清空所有字典引用。
        forest = SessionForest("s", max_nodes=2)
        first = _append(forest, request_id="r0")
        _append(forest, request_id="r1", parent_seq=first)
        with pytest.raises(RuntimeError, match="exceeded max_nodes=2"):
            _append(forest, request_id="r2", parent_seq=first)
        forest.phase = SessionPhase.FINALIZED
        with pytest.raises(RuntimeError, match="finalized"):
            _append(forest, request_id="r3")
        forest.detach_all_refs()
        assert forest.nodes == {}
        assert forest.children == {}
        assert forest.by_request_id == {}

    def test_template_rendered_defaults_true_and_keeps_false(self):
        # 行为：template_rendered 默认 True；显式 False 的未渲染节点在森林中原样保留供增量 R3 禁用作判断。
        forest = SessionForest("s")
        rendered = _append(forest, request_id="r0")
        unrendered = _append(
            forest,
            request_id="r1",
            parent_seq=rendered,
            multimodal_prefix_eligible=True,
            template_rendered=False,
        )
        assert forest.nodes[rendered].template_rendered is True
        assert forest.nodes[unrendered].template_rendered is False
        assert _node(template_rendered=False).template_rendered is False

    def test_match_prefix_plain_multimodal_and_int32_pack(self):
        # 行为：match_prefix 按 matcher/tools/template_args/media_keys 找最深匹配并返回紧凑 PrefixMatch；
        # int32 打包解包往返一致且越界显式报错；多模态资格开关与 rejected_phase 生效。
        forest = SessionForest("s")
        tools = [{"name": "Agent"}]
        template_args = {"enable_thinking": False}
        root = _append(
            forest,
            request_id="r0",
            prompt_delta_ids=(1, 2),
            completion_ids=(3,),
            expert_ref="e0",
            expert_layout=(2, 3, "<f4"),
            delta_messages=(
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
            ),
            tools=tools,
            template_args=template_args,
            multimodal_prefix_eligible=True,
        )
        text_child = _append(
            forest,
            request_id="r1",
            parent_seq=root,
            prompt_delta_ids=(4,),
            completion_ids=(5,),
            expert_ref="e1",
            expert_layout=(2, 3, "<f4"),
            delta_messages=(
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "b"},
            ),
            tools=tools,
            template_args=template_args,
            multimodal_prefix_eligible=False,
        )
        mm_child = _append(
            forest,
            request_id="r2",
            parent_seq=root,
            prompt_delta_ids=(6,),
            completion_ids=(7,),
            expert_ref="e2",
            expert_layout=(4, 5, "<f4"),
            delta_messages=(
                {"role": "user", "content": "pic"},
                {"role": "assistant", "content": "c"},
            ),
            tools=tools,
            template_args=template_args,
            media_keys=("img",),
            media_data=("IMG",),
            finish_reason="length",
            shared_stop_text="stop-token",
            multimodal_prefix_eligible=True,
        )
        matcher = StrictMessageMatcher()
        text_messages = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "b"},
        ]
        match = forest.match_prefix(
            messages=text_messages,
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert match.parent_seq == text_child
        assert match.matched_message_count == 4
        assert match.token_count == 5
        assert unpack_token_ids(match.token_ids_bytes) == [1, 2, 3, 4, 5]
        assert match.routed is True
        assert match.expert_layout == (2, 3, "<f4")
        assert match.multimodal_prefix_eligible is False
        assert match.parent_finish_reason == "stop"

        gated = forest.match_prefix(
            messages=text_messages,
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
            require_multimodal_eligible=True,
        )
        assert gated.parent_seq == root
        assert gated.matched_message_count == 2
        assert unpack_token_ids(gated.token_ids_bytes) == [1, 2, 3]

        mm_messages = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "pic"},
            {"role": "assistant", "content": "c"},
        ]
        mm_match = forest.match_prefix(
            messages=mm_messages,
            tools=tools,
            template_args=template_args,
            media_keys=("img",),
            matcher=matcher,
            require_multimodal_eligible=True,
        )
        assert mm_match.parent_seq == mm_child
        assert mm_match.matched_message_count == 4
        assert mm_match.matched_media_count == 1
        assert mm_match.token_count == 5
        assert mm_match.routed is True
        assert mm_match.expert_layout == (4, 5, "<f4")
        assert mm_match.multimodal_prefix_eligible is True
        assert mm_match.shared_stop_text == "stop-token"
        assert mm_match.parent_finish_reason == "length"
        assert mm_match.parent_messages == (
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "pic"},
            {"role": "assistant", "content": "c"},
        )
        assert unpack_token_ids(mm_match.token_ids_bytes) == [1, 2, 3, 6, 7]

        no_match = forest.match_prefix(
            messages=text_messages,
            tools=[{"name": "Other"}],
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert no_match == PrefixMatch.empty()
        assert pack_token_ids([(1, 2), (), (3,)]) == pack_token_ids([(1, 2, 3)])
        assert unpack_token_ids(pack_token_ids([])) == []
        with pytest.raises(OverflowError):
            pack_token_ids([(2**31,)])

        forest.phase = SessionPhase.FINALIZED
        rejected = forest.match_prefix(
            messages=text_messages,
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert rejected == PrefixMatch.empty(rejected_phase=SessionPhase.FINALIZED)

    def test_match_prefix_mismatch_reason_classification(self):
        # 行为：空会话首次请求记 new_root；线性叶续写 reason 为 None；内容/工具参数/工具表失配及
        # 歧义兄弟与在非叶祖先处分叉均由轻量分类器给出首个失配维度摘要。
        matcher = StrictMessageMatcher()
        tools = [{"name": "Bash"}]
        template_args = {"enable_thinking": False}
        root_messages = (
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": "reply",
                "tool_calls": [_tool_call('{"command":"ls"}', name="Bash")],
            },
        )
        forest = SessionForest("diag")
        empty = forest.match_prefix(
            messages=list(root_messages),
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert empty.parent_seq is None
        assert empty.mismatch_reason == "new_root"

        root = _append(
            forest,
            request_id="r0",
            tools=tools,
            template_args=template_args,
            delta_messages=root_messages,
        )
        linear = forest.match_prefix(
            messages=[*root_messages, {"role": "user", "content": "next"}],
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert linear.parent_seq == root
        assert linear.mismatch_reason is None

        content = forest.match_prefix(
            messages=[
                {"role": "user", "content": "other"},
                *root_messages[1:],
            ],
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert content.parent_seq is None
        assert content.mismatch_reason == "content_diff"

        tool_args = forest.match_prefix(
            messages=[
                root_messages[0],
                {
                    "role": "assistant",
                    "content": "reply",
                    "tool_calls": [_tool_call('{"command":"pwd"}', name="Bash")],
                },
            ],
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert tool_args.parent_seq is None
        assert tool_args.mismatch_reason == "tool_args_diff"

        tools_diff = forest.match_prefix(
            messages=list(root_messages),
            tools=[{"name": "Edit"}],
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert tools_diff.parent_seq is None
        assert tools_diff.mismatch_reason == "tools_diff"

        _append(
            forest,
            request_id="r1",
            parent_seq=root,
            tools=tools,
            template_args=template_args,
            delta_messages=(
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "child"},
            ),
        )
        interior = forest.match_prefix(
            messages=[
                *root_messages,
                {"role": "user", "content": "different-next"},
                {"role": "assistant", "content": "other"},
            ],
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert interior.parent_seq == root
        assert interior.mismatch_reason == "content_diff"

        ambiguous = SessionForest("ambiguous")
        for request_id in ("a0", "a1"):
            _append(
                ambiguous,
                request_id=request_id,
                tools=tools,
                template_args=template_args,
                delta_messages=root_messages,
            )
        ambiguous_match = ambiguous.match_prefix(
            messages=list(root_messages),
            tools=tools,
            template_args=template_args,
            media_keys=(),
            matcher=matcher,
        )
        assert ambiguous_match.parent_seq is None
        assert ambiguous_match.mismatch_reason == "ambiguous_sibling"

    def test_match_exact_messages_template_args_and_min_seq(self):
        # 行为：match_exact_messages 精确匹配终态路径，同内容兄弟取最小 seq，template_args=None 跳过模板参数检查。
        forest = SessionForest("s")
        tools = [{"name": "Agent"}]
        root = _append(
            forest,
            request_id="r0",
            tools=tools,
            template_args={"t": 1},
            delta_messages=(
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
            ),
        )
        child_a = _append(
            forest,
            request_id="r1",
            parent_seq=root,
            completion_ids=(3,),
            tools=tools,
            template_args={"t": 1},
            delta_messages=(
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "b"},
            ),
        )
        _append(
            forest,
            request_id="r2",
            parent_seq=root,
            completion_ids=(4,),
            tools=tools,
            template_args={"t": 1},
            delta_messages=(
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "b"},
            ),
        )
        messages = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "b"},
        ]
        matcher = StrictMessageMatcher()
        path = forest.match_exact_messages(messages=messages, tools=tools, matcher=matcher)
        assert path is not None
        assert [node.seq for node in path] == [root, child_a]
        assert (
            forest.match_exact_messages(messages=messages, tools=tools, matcher=matcher, template_args={"t": 2})
            is None
        )
        assert (
            forest.match_exact_messages(messages=messages, tools=tools, matcher=matcher, template_args={"t": 1})
            is not None
        )
        assert forest.path_matches_messages(
            path, messages=messages, tools=tools, matcher=matcher, template_args={"t": 1}
        )
        assert not forest.path_matches_messages(path, messages=messages[:-1], tools=tools, matcher=matcher)
        assert not forest.path_matches_messages(path, messages=messages, tools=[{"name": "Other"}], matcher=matcher)

    def test_get_turn_tokens_tail_and_unleased_rejection(self):
        # 行为：get_turn_tokens 回溯紧贴 completion 之前至多 3 个上下文 token；未知或非租约轮抛 ValueError。
        forest = SessionForest("s")
        root = _append(
            forest,
            request_id="r0",
            model_step=0,
            prompt_delta_ids=(11,),
            completion_ids=(21, 22),
            finish_reason="stop",
            routed_experts_shared=True,
        )
        child = _append(
            forest,
            request_id="r1",
            parent_seq=root,
            model_step=1,
            prompt_delta_ids=(31,),
            completion_ids=(41, 42),
            finish_reason="length",
            routed_experts_shared=True,
        )
        assert forest.get_turn_tokens("r0") == {
            "prompt_tail": [11],
            "output_ids": [21, 22],
            "finish_reason": "stop",
        }
        assert forest.get_turn_tokens("r1") == {
            "prompt_tail": [21, 22, 31],
            "output_ids": [41, 42],
            "finish_reason": "length",
        }
        bad = _append(
            forest,
            request_id="unleased",
            parent_seq=child,
            model_step=None,
            finish_reason=None,
            routed_experts_shared=False,
        )
        assert bad == 2
        for request_id in ("missing", "", "unleased"):
            with pytest.raises(ValueError, match="Expected one committed leased turn"):
                forest.get_turn_tokens(request_id)


def _pipeline(**overrides):
    flags = dict(
        matcher=resolve_matcher("strict"),
        enable_last_assistant_rollback=False,
        mask_truncated_turns=True,
        require_routed_experts=False,
        include_tool_turns=False,
    )
    flags.update(overrides)
    return ExportPipeline.from_legacy_flags(**flags)


def _run(forest, observed_request_ids=None, **flags):
    return _pipeline(**flags).run(forest, session_id="s", observed_request_ids=observed_request_ids)


class TestExportPipeline:
    """四阶段导出管线、保守回滚、8 字段账本与新旧统一 ToolTurn。"""

    def test_export_session_incomplete_failures_and_provenance_runtime_error(self):
        # 行为：缺失观测/重复观测/缺失记录/未观测祖先/缺失 R3 返回 Failure("TRACE_INCOMPLETE","trace",...)；
        # 无租约或缺 provenance 节点混入抛 RuntimeError；MoE/Dense 混拼抛 ValueError。
        Failure = _import_failure()
        assert isinstance(_run(SessionForest("empty"), ["r"]), Failure)
        forest = SessionForest("s")
        root = _append(
            forest,
            request_id="r0",
            prompt_delta_ids=(11,),
            completion_ids=(21, 22),
            finish_reason="stop",
        )
        child = _append(forest, request_id="r1", parent_seq=root, prompt_delta_ids=(12,), completion_ids=(23,))
        for observed in (["r0", "r0"], ["missing"], [], ["r1"]):
            result = _run(forest, observed)
            assert isinstance(result, Failure)
            assert (result.code, result.phase) == ("TRACE_INCOMPLETE", "trace")
        missing_experts = _run(forest, ["r0", "r1"], require_routed_experts=True)
        assert isinstance(missing_experts, Failure)
        assert missing_experts.code == "TRACE_INCOMPLETE"

        # 无租约节点：request_id/model_step/finish_reason 任一缺失都必须阻断
        for overrides in (
            {"request_id": None, "model_step": None, "finish_reason": None},
            {"model_step": None},
            {"finish_reason": None},
        ):
            bad_forest = SessionForest("bad")
            bad_root = _append(bad_forest, request_id="root")
            _append(bad_forest, parent_seq=bad_root, **{"request_id": "badchild", **overrides})
            with pytest.raises(RuntimeError, match="missing sampling provenance"):
                _run(bad_forest, None)

        # 混合 MoE/Dense 显式报错
        mixed = SessionForest("mixed")
        mixed_root = _append(mixed, request_id="m0", expert_ref="e0")
        _append(mixed, request_id="m1", parent_seq=mixed_root, expert_ref=None)
        with pytest.raises(ValueError, match="Inconsistent routed_experts"):
            _run(mixed, ["m0", "m1"])
        assert child == 1  # 观测路径校验通过时 child 正常追加

    def test_pick_runs_before_claim_and_rejects_invalid_leaf_sets(self):
        # 行为：Pick 在 Claim 之前执行，被弃叶不能提前归属共享祖先；Pick 返回重复或非子集叶抛 ValueError。
        forest = SessionForest("s")
        root = _append(
            forest,
            request_id="r0",
            prompt_delta_ids=(11,),
            completion_ids=(21, 22),
            delta_messages=(
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "a"},
            ),
        )
        _append(
            forest,
            request_id="r1",
            parent_seq=root,
            prompt_delta_ids=(12,),
            completion_ids=(31,),
            delta_messages=(
                {"role": "user", "content": "n1"},
                {"role": "assistant", "content": "b"},
            ),
        )
        _append(
            forest,
            request_id="r2",
            parent_seq=root,
            prompt_delta_ids=(13,),
            completion_ids=(41,),
            delta_messages=(
                {"role": "user", "content": "n2"},
                {"role": "assistant", "content": "c"},
            ),
        )
        seen = []

        def pick_second(leaves, forest_arg):
            seen.extend(leaf.leaf_seq for leaf in leaves)
            return [leaves[-1]]

        traces, stats = _run(forest, None, picker=pick_second)
        assert seen == [1, 2]
        assert len(traces) == 1
        assert traces[0]["request_ids"] == ["r0", "r2"]
        assert traces[0]["labels"] == [-100, 21, 22, -100, 41]
        assert stats["supervised_tokens"] == 3
        assert stats["rollback_dropped_tokens"] == 1
        assert stats["rollback_dropped_request_ids"] == ["r1"]
        assert stats["unpromoted_ancestor_tokens"] == 0

        with pytest.raises(ValueError, match="Invalid Pick result"):
            _run(forest, None, picker=lambda leaves, _: [leaves[0], leaves[0]])
        with pytest.raises(ValueError, match="Invalid Pick result"):
            _run(forest, None, picker=lambda leaves, _: [LeafTrace(leaf_seq=99, path=())])

    def test_rollback_retracts_unique_replacement_only(self):
        # 行为：开启末轮助手回滚时，唯一精确前缀替换撤回旧叶并计入 rollback 桶；关闭时全部保留。
        forest = SessionForest("s")
        _append(
            forest,
            request_id="bad",
            prompt_delta_ids=(11,),
            completion_ids=(21,),
            delta_messages=(
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "bad"},
            ),
        )
        _append(
            forest,
            request_id="retry",
            prompt_delta_ids=(12,),
            completion_ids=(22,),
            delta_messages=(
                {"role": "user", "content": "task"},
                {"role": "user", "content": "feedback"},
                {"role": "assistant", "content": "ok"},
            ),
        )
        kept, _ = _run(forest, ["bad", "retry"])
        assert len(kept) == 2
        rolled, stats = _run(forest, ["bad", "retry"], enable_last_assistant_rollback=True)
        assert len(rolled) == 1
        assert rolled[0]["request_ids"] == ["retry"]
        assert rolled[0]["labels"] == [-100, 22]
        assert stats == {
            "observed_generated_tokens": 2,
            "supervised_tokens": 1,
            "dropped_generated_tokens": 1,
            "rollback_dropped_tokens": 1,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 0,
            "rollback_dropped_request_ids": ["bad"],
            "unpromoted_ancestor_request_ids": [],
        }

    def test_rollback_preserves_ambiguous_siblings_and_echoed_actions(self):
        # 行为：同前缀歧义兄弟全部保留；旧动作在新路径后续历史中仍回显时保留旧叶。
        ambiguous = SessionForest("ambiguous")
        task = {"role": "user", "content": "task"}
        for rid, content, token in (("bad1", "bad1", 21), ("bad2", "bad2", 23)):
            _append(
                ambiguous,
                request_id=rid,
                prompt_delta_ids=(11,),
                completion_ids=(token,),
                delta_messages=(task, {"role": "assistant", "content": content}),
            )
        _append(
            ambiguous,
            request_id="retry",
            prompt_delta_ids=(12,),
            completion_ids=(22,),
            delta_messages=(
                task,
                {"role": "user", "content": "feedback"},
                {"role": "assistant", "content": "ok"},
            ),
        )
        traces, _ = _run(ambiguous, ["bad1", "bad2", "retry"], enable_last_assistant_rollback=True)
        assert len(traces) == 3
        assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22, 23]

        echoed = SessionForest("echoed")
        call = _tool_call('{"command":"ls"}', name="Bash")
        _append(
            echoed,
            request_id="old",
            prompt_delta_ids=(11,),
            completion_ids=(21,),
            delta_messages=(
                task,
                {"role": "assistant", "content": "old", "tool_calls": [call]},
            ),
        )
        _append(
            echoed,
            request_id="new",
            prompt_delta_ids=(12,),
            completion_ids=(22,),
            delta_messages=(
                task,
                {"role": "assistant", "content": "echo", "tool_calls": [call]},
                {"role": "tool", "content": "ok"},
                {"role": "assistant", "content": "done"},
            ),
        )
        echo_traces, _ = _run(echoed, ["old", "new"], enable_last_assistant_rollback=True)
        assert len(echo_traces) == 2
        assert sorted(label for trace in echo_traces for label in trace["labels"] if label != -100) == [21, 22]

    def test_rollback_conservatively_skips_merged_user_and_tail_insert(self):
        # 行为：合并既有 user 或在末尾 system 前插入 user 等非精确前缀匹配情形保持保守跳过（J-06）。
        merged = SessionForest("merged")
        system = {"role": "system", "content": "s"}
        task = {"role": "user", "content": "task"}
        _append(
            merged,
            request_id="old",
            prompt_delta_ids=(11,),
            completion_ids=(21,),
            delta_messages=(system, task, {"role": "assistant", "content": "bad"}),
        )
        _append(
            merged,
            request_id="new",
            prompt_delta_ids=(12,),
            completion_ids=(22,),
            delta_messages=(system, {"role": "user", "content": "task+39"}, {"role": "assistant", "content": "ok"}),
        )
        merged_traces, _ = _run(merged, ["old", "new"], enable_last_assistant_rollback=True)
        assert len(merged_traces) == 2

        inserted = SessionForest("inserted")
        _append(
            inserted,
            request_id="old",
            prompt_delta_ids=(11,),
            completion_ids=(21,),
            delta_messages=(system, task, {"role": "assistant", "content": "bad"}),
        )
        _append(
            inserted,
            request_id="new",
            prompt_delta_ids=(12,),
            completion_ids=(22,),
            delta_messages=(
                system,
                task,
                {"role": "assistant", "content": "bad"},
                {"role": "user", "content": "+39"},
                {"role": "system", "content": "tail"},
                {"role": "assistant", "content": "ok"},
            ),
        )
        inserted_traces, _ = _run(inserted, ["old", "new"], enable_last_assistant_rollback=True)
        assert len(inserted_traces) == 2

    def test_clean_leaf_first_tie_break_selection(self):
        # 行为：同深度叶平局默认按逻辑序 seq；clean_leaf_first_tie_break=True 时优先非截断干净叶。
        forest = SessionForest("s")
        root = _append(
            forest,
            request_id="root",
            prompt_delta_ids=(11,),
            completion_ids=(21, 22),
            finish_reason="stop",
        )
        _append(
            forest,
            request_id="trunc",
            parent_seq=root,
            prompt_delta_ids=(12,),
            completion_ids=(23,),
            finish_reason="length",
        )
        _append(
            forest,
            request_id="clean",
            parent_seq=root,
            prompt_delta_ids=(13,),
            completion_ids=(24,),
            finish_reason="stop",
        )
        observed = ["root", "trunc", "clean"]
        default_traces, default_stats = _run(forest, observed)
        clean_traces, clean_stats = _run(forest, observed, clean_leaf_first_tie_break=True)
        assert [trace["finish_reason"] for trace in default_traces] == ["length", "stop"]
        assert [trace["finish_reason"] for trace in clean_traces] == ["stop", "length"]
        assert default_traces[0]["labels"] == [-100, 21, 22, -100, -100]
        assert clean_traces[0]["labels"] == [-100, 21, 22, -100, 24]
        assert (
            default_stats
            == clean_stats
            == {
                "observed_generated_tokens": 4,
                "supervised_tokens": 3,
                "dropped_generated_tokens": 1,
                "rollback_dropped_tokens": 0,
                "unpromoted_ancestor_tokens": 0,
                "truncated_masked_tokens": 1,
                "rollback_dropped_request_ids": [],
                "unpromoted_ancestor_request_ids": [],
            }
        )

    def test_account_ledger_conservation(self):
        # 行为：8 字段四桶账本在截断/0-token 空轮/未提升祖先/被弃叶下保持 observed == supervised + truncated + rollback + ancestor。
        forest = SessionForest("s")
        root = _append(
            forest,
            request_id="r0",
            prompt_delta_ids=(11,),
            completion_ids=(21, 22),
            finish_reason="stop",
        )
        _append(
            forest,
            request_id="trunc",
            parent_seq=root,
            prompt_delta_ids=(12,),
            completion_ids=(23, 24, 25),
            finish_reason="length",
        )
        _append(
            forest,
            request_id="ok",
            parent_seq=root,
            prompt_delta_ids=(13,),
            completion_ids=(26,),
            finish_reason="stop",
        )
        _append(
            forest,
            request_id="empty",
            prompt_delta_ids=(14,),
            completion_ids=(),
            finish_reason="length",
        )
        traces, stats = _run(forest, ["r0", "trunc", "ok", "empty"])
        assert len(traces) == 3
        assert set(stats) == {
            "observed_generated_tokens",
            "supervised_tokens",
            "dropped_generated_tokens",
            "rollback_dropped_tokens",
            "unpromoted_ancestor_tokens",
            "truncated_masked_tokens",
            "rollback_dropped_request_ids",
            "unpromoted_ancestor_request_ids",
        }
        assert stats == {
            "observed_generated_tokens": 6,
            "supervised_tokens": 3,
            "dropped_generated_tokens": 3,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 3,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }
        assert stats["observed_generated_tokens"] == (
            stats["supervised_tokens"]
            + stats["truncated_masked_tokens"]
            + stats["rollback_dropped_tokens"]
            + stats["unpromoted_ancestor_tokens"]
        )

        unpromoted = SessionForest("u")
        uroot = _append(
            unpromoted,
            request_id="r0",
            prompt_delta_ids=(11,),
            completion_ids=(21, 22),
            finish_reason="stop",
        )
        _append(
            unpromoted,
            request_id="r1",
            parent_seq=uroot,
            prompt_delta_ids=(12,),
            completion_ids=(31,),
            finish_reason="stop",
        )
        _append(
            unpromoted,
            request_id="r2",
            parent_seq=uroot,
            prompt_delta_ids=(13,),
            completion_ids=(41,),
            finish_reason="length",
        )
        empty_traces, bucket_stats = _run(unpromoted, ["r0", "r1", "r2"], picker=lambda leaves, _: [])
        assert empty_traces == []
        assert bucket_stats == {
            "observed_generated_tokens": 4,
            "supervised_tokens": 0,
            "dropped_generated_tokens": 4,
            "rollback_dropped_tokens": 2,
            "unpromoted_ancestor_tokens": 2,
            "truncated_masked_tokens": 0,
            "rollback_dropped_request_ids": ["r1", "r2"],
            "unpromoted_ancestor_request_ids": ["r0"],
        }

    def test_tool_turns_and_mask_difference_between_new_and_legacy_exports(self):
        # 行为：export_session 默认屏蔽 length 轮且不产出其 ToolTurn；export_by_messages / export_latest_chain
        # 不屏蔽并带 truncated=True；无租约 finish_reason=None 安全跳过、request_id None 兜底为空串；
        # include_tool_turns=False 不输出 tool_turns 键。
        tools = [{"name": "Agent", "input_schema": {"required": ["prompt"]}}]
        forest = SessionForest("s")
        root = _append(
            forest,
            request_id="r0",
            model_step=0,
            prompt_delta_ids=(11,),
            completion_ids=(21,),
            tools=tools,
            finish_reason="stop",
            delta_messages=(
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "a"},
            ),
        )
        child = _append(
            forest,
            request_id="r1",
            parent_seq=root,
            model_step=1,
            prompt_delta_ids=(12,),
            completion_ids=(22, 23),
            tools=tools,
            finish_reason="length",
            delta_messages=(
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "cut"},
            ),
        )
        observed = ["r0", "r1"]
        plain_traces, _ = _run(forest, observed)
        plain = plain_traces[0]
        assert "tool_turns" not in plain
        assert plain["input_ids"] == [11, 21, 12, 22, 23]
        assert plain["labels"] == [-100, 21, -100, -100, -100]
        assert plain["finish_reason"] == "length"
        assert plain["response_model_steps"] == [0, 1, 1, 1]
        assert plain["request_ids"] == ["r0", "r1"]

        masked_traces, _ = _run(forest, observed, include_tool_turns=True)
        masked = masked_traces[0]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in masked["tool_turns"]] == [("r0", 1, 2, False)]

        messages = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "cut"},
        ]
        matcher = resolve_matcher("strict")
        legacy_plain = ExportPipeline.export_by_messages(
            forest,
            session_id="s",
            messages=messages,
            tools=tools,
            matcher=matcher,
        )
        assert "tool_turns" not in legacy_plain
        assert "finish_reason" not in legacy_plain
        assert "response_model_steps" not in legacy_plain
        legacy = ExportPipeline.export_by_messages(
            forest,
            session_id="s",
            messages=messages,
            tools=tools,
            matcher=matcher,
            expected_request_ids=observed,
            include_tool_turns=True,
        )
        assert legacy["input_ids"] == [11, 21, 12, 22, 23]
        assert legacy["labels"] == [-100, 21, -100, 22, 23]
        assert legacy["response_model_steps"] == [0, 1, 1, 1]
        assert legacy["request_ids"] == ["r0", "r1"]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in legacy["tool_turns"]] == [
            ("r0", 1, 2, False),
            ("r1", 3, 5, True),
        ]
        by_path = ExportPipeline.export_by_path(
            forest,
            session_id="s",
            path=forest.path_to(child),
            expected_request_ids=observed,
            include_tool_turns=True,
        )
        assert by_path == legacy
        with pytest.raises(ValueError, match="Transcript request IDs do not match"):
            ExportPipeline.export_by_messages(
                forest,
                session_id="s",
                messages=messages,
                tools=tools,
                matcher=matcher,
                expected_request_ids=["r0"],
            )

        latest_plain = ExportPipeline.export_latest_chain(forest, session_id="s")
        assert "tool_turns" not in latest_plain
        assert "response_model_steps" not in latest_plain
        latest = ExportPipeline.export_latest_chain(forest, session_id="s", include_tool_turns=True)
        assert latest["labels"] == [-100, 21, -100, 22, 23]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in latest["tool_turns"]] == [
            ("r0", 1, 2, False),
            ("r1", 3, 5, True),
        ]

        empty_turn = SessionForest("empty-turn")
        _append(
            empty_turn,
            request_id=None,
            model_step=None,
            prompt_delta_ids=(11,),
            completion_ids=(31,),
            tools=tools,
            finish_reason=None,
            delta_messages=(
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "x"},
            ),
        )
        skipped = ExportPipeline.export_latest_chain(empty_turn, session_id="empty-turn", include_tool_turns=True)
        assert skipped["tool_turns"] == []
        assert skipped["labels"] == [-100, 31]

        unleased_stop = SessionForest("unleased-stop")
        _append(
            unleased_stop,
            request_id=None,
            model_step=None,
            prompt_delta_ids=(11,),
            completion_ids=(31,),
            tools=tools,
            finish_reason="stop",
            delta_messages=(
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "x"},
            ),
        )
        fallback = ExportPipeline.export_latest_chain(
            unleased_stop, session_id="unleased-stop", include_tool_turns=True
        )
        assert fallback["tool_turns"] == [ToolTurn.from_tools(1, 2, "", tools, False)]

    def test_materialize_image_data_and_response_flag(self):
        # 行为：物化链时汇总 media_data，仅后续节点含媒体时置 image_data_in_response=True。
        forest = SessionForest("s")
        root = _append(
            forest,
            request_id="r0",
            prompt_delta_ids=(11,),
            completion_ids=(21,),
            media_keys=("k0",),
            media_data=("IMG0",),
            delta_messages=(
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "a"},
            ),
        )
        root_trace = ExportPipeline.export_latest_chain(forest, session_id="s")
        assert root_trace["image_data"] == ["IMG0"]
        assert "image_data_in_response" not in root_trace

        _append(
            forest,
            request_id="r1",
            parent_seq=root,
            prompt_delta_ids=(12,),
            completion_ids=(22,),
            media_keys=("k1",),
            media_data=("IMG1",),
            delta_messages=(
                {"role": "user", "content": "pic"},
                {"role": "assistant", "content": "b"},
            ),
        )
        child_trace = ExportPipeline.export_latest_chain(forest, session_id="s")
        assert child_trace["image_data"] == ["IMG0", "IMG1"]
        assert child_trace["image_data_in_response"] is True
