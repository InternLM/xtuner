"""vLLM request payload preserves read-only RolloutState messages.

- TestVllmRequestPayload
  - test_image_data_rewrites_only_the_request_copy
"""

import copy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from xtuner.v1.data_proto.rl_data import RolloutState


def _load_worker_class():
    modules = {name: ModuleType(name) for name in ("vllm", "vllm.entrypoints", "vllm.entrypoints.openai")}
    api_server = ModuleType("vllm.entrypoints.openai.api_server")
    api_server.run_server = Mock()
    cli_args = ModuleType("vllm.entrypoints.openai.cli_args")
    cli_args.make_arg_parser = Mock()
    cli_args.validate_parsed_serve_args = Mock()
    entrypoint_utils = ModuleType("vllm.entrypoints.utils")
    entrypoint_utils.cli_env_setup = Mock()
    vllm_utils = ModuleType("vllm.utils")
    vllm_utils.FlexibleArgumentParser = Mock
    modules.update(
        {
            "vllm.entrypoints.openai.api_server": api_server,
            "vllm.entrypoints.openai.cli_args": cli_args,
            "vllm.entrypoints.utils": entrypoint_utils,
            "vllm.utils": vllm_utils,
        }
    )
    with patch.dict(sys.modules, modules):
        from xtuner.v1.rl.rollout.vllm import vLLMWorker

    return vLLMWorker


class TestVllmRequestPayload:
    """图片路径改写只作用于请求副本的公开行为。"""

    def test_image_data_rewrites_only_the_request_copy(self):
        # 含 image_data 的请求把 URL 改为 file:// 并移除 image_wh，源 message 的嵌套字典保持原值。
        worker_class = _load_worker_class()
        worker = worker_class.__new__(worker_class)
        worker.config = SimpleNamespace(model_path="model")
        worker.enable_return_routed_experts = False
        message = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "placeholder", "image_wh": [112, 112]}},
                    {"type": "text", "text": "Describe this."},
                ],
            }
        ]
        state = RolloutState(message=message, extra_fields={"image_data": ["/tmp/image.png"]})
        original = copy.deepcopy(message)

        payload = worker._get_request_payload(state)

        assert state.message == original
        request_image = payload["messages"][0]["content"][0]["image_url"]
        assert request_image == {"url": "file:///tmp/image.png"}
        assert state.message[0]["content"][0]["image_url"] == original[0]["content"][0]["image_url"]
        assert payload["messages"] is not state.message
        assert payload["messages"][0] is not state.message[0]
        assert payload["messages"][0]["content"][0] is not state.message[0]["content"][0]
