import asyncio
import os
import traceback
from argparse import Namespace
from typing import Any, Dict, List, Mapping, Union

import numpy as np
import ray
import requests
import torch
from vllm.entrypoints.openai.api_server import run_server
from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.utils import cli_env_setup
from vllm.utils import FlexibleArgumentParser

from xtuner.v1.data_proto.rl_data import RolloutState, Status, update_status_from_finish_reason
from xtuner.v1.utils.device import get_device, get_torch_device_module

from .rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from .utils import compute_route_block_hashes
from .worker import RolloutConfig, RolloutWorker


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


def stateless_init_process_group(master_address, master_port, rank, world_size, device):
    """VLLM provides `StatelessProcessGroup` to create a process group without
    considering the global process group in torch.distributed.

    It is recommended to create `StatelessProcessGroup`, and then initialize the data-plane communication (NCCL)
    between external (train processes) and vLLM workers.
    """
    from vllm.distributed.utils import StatelessProcessGroup

    pg = StatelessProcessGroup.create(host=master_address, port=master_port, rank=rank, world_size=world_size)

    if DEVICE == "npu":
        from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

        pynccl = PyHcclCommunicator(pg, device=device)
    else:
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        pynccl = PyNcclCommunicator(pg, device=device)
    return pynccl


class WorkerWrap:
    def init_process_group(
        self, master_address, master_port, rank_offset, world_size, group_name, backend="hccl", use_ray=False
    ):
        """Init torch process group for model weights update."""
        assert torch.distributed.is_initialized(), "default torch process group must be initialized"
        assert group_name != "", "group name must not be empty"

        rank = torch.distributed.get_rank() + rank_offset
        self._model_update_with_ray = use_ray
        if use_ray:
            import ray.util.collective as collective

            collective.init_collective_group(world_size=world_size, rank=rank, backend=backend, group_name=group_name)
            self._model_update_group = group_name
        else:
            self._model_update_group = stateless_init_process_group(
                master_address,
                master_port,
                rank,
                world_size,
                self.device,
            )
        print(
            f"init_process_group: master_address={master_address}, master_port={master_port}, ",
            f"rank={rank}, world_size={world_size}, group_name={group_name}",
        )

    def update_weight_npu_ipc(self, data):
        import base64
        import json
        from multiprocessing.reduction import ForkingPickler

        if isinstance(data, str):
            data = json.loads(data)

        def _construct(item):
            func, args = item
            args = list(args)
            args[6] = DEVICE_MODULE.current_device()
            return func(*args)

        serialized_data = data["serialized_named_tensors"]
        if isinstance(serialized_data, list):
            serialized_data = serialized_data[self.global_rank]
        weights = ForkingPickler.loads(base64.b64decode(serialized_data))
        weights = [(k, _construct(v)) for k, v in weights]
        DEVICE_MODULE.synchronize()
        self.model_runner.model.load_weights(weights=weights)
        del weights
        DEVICE_MODULE.synchronize()
        DEVICE_MODULE.empty_cache()

    def get_worker_pids(self):
        current_pid = os.getpid()
        return current_pid


@ray.remote
class VllmServerWrapper:
    def __init__(self, server_namespace: Namespace):
        cli_env_setup()
        server_args = getattr(server_namespace, "args", Namespace())
        env = getattr(server_namespace, "env", {})
        for k, v in env.items():
            os.environ[k] = str(v)
        try:
            asyncio.run(run_server(server_args))
        except Exception as e:
            error_msg = f"Failed to start server in VllmServerWrapper: {type(e).__name__}: {str(e)}"
            stack_trace = traceback.format_exc()
            print(error_msg)
            print(stack_trace)
            raise  # Re-raise the exception to prevent silent failure

    def actor_health(self):
        return "healthy"


# Add a dummy task.
def run_lmdeploy_server_wrapper(server_namespace: Namespace):
    return ray.get(VllmServerWrapper.remote(server_namespace).actor_health.remote())  # type: ignore


class vLLMWorker(RolloutWorker):
    @classmethod
    def build_rollout_topology(
        cls,
        config: RolloutConfig,
        rank_bundle_idx_list: list[tuple[int, int]],
        rank_to_dist_init_addr: Mapping[int, str],
    ) -> RolloutTopology:
        """Build one vLLM API server per logical inference engine.

        The API server owns every placement-group bundle in its engine; vLLM's Ray executor uses those bundles to
        launch the internal DP/TP workers.
        """
        if config.expert_parallel_size > 1:
            raise ValueError(
                "vLLM rollout backend does not support expert_parallel_size > 1; "
                "set expert_parallel_size=1 or use a backend that supports EP."
            )

        num_gpus_per_engine = config.tensor_parallel_size
        num_workers = len(rank_bundle_idx_list)
        if num_workers % num_gpus_per_engine != 0:
            raise ValueError(
                f"num_rollout_workers={num_workers} must be divisible by num_gpus_per_engine={num_gpus_per_engine}."
            )

        engines = []
        for engine_start in range(0, num_workers, num_gpus_per_engine):
            engine_meta = rank_bundle_idx_list[engine_start : engine_start + num_gpus_per_engine]
            engine_ranks = tuple(rank for rank, _ in engine_meta)
            engine_bundle_idxs = tuple(bundle_idx for _, bundle_idx in engine_meta)
            server_rank = engine_ranks[0]
            engines.append(
                RolloutEngine(
                    engine_ranks=engine_ranks,
                    dist_init_addr=rank_to_dist_init_addr[server_rank],
                    server_processes=(
                        RolloutServerProcess(
                            worker_rank=server_rank,
                            placement_group_bundle_idxs=engine_bundle_idxs,
                            weight_update_ranks=engine_ranks,
                            inference_engine_ranks=engine_ranks,
                        ),
                    ),
                )
            )

        return RolloutTopology(engines=tuple(engines))

    def __init__(
        self,
        config: RolloutConfig,
        rank: int,
        master_addr: str,
        master_port: int,
        world_size: int,
        accelerator: str = "GPU",
    ):
        super().__init__(config, rank, master_addr, master_port, world_size, accelerator)
        self.router_func = ""
        self.server_func = run_lmdeploy_server_wrapper
        self.endpoints["health_generate"] = "health"
        self.endpoints["v1/chat/completions"] = "v1/chat/completions"
        self.endpoints["generate"] = "v1/chat/completions"
        self.endpoints["sleep"] = "sleep"
        self.endpoints["wake_up"] = "wake_up"
        self.endpoints["models"] = "models"
        self.endpoints["update_weights"] = "update_weights"
        # self.endpoints['abort_request'] = "abort_request"
        self.api_keys = self.config.api_key
        self.model_name = self.config.model_name
        self.enable_return_routed_experts = self.config.enable_return_routed_experts
        self.dp_size = self.config.data_parallel_size
        assert self.dp_size > 0, "data_parallel_size must be > 0"
        assert self.config.tensor_parallel_size % self.dp_size == 0, (
            f"tensor_parallel_size ({self.config.tensor_parallel_size}) must be divisible by data_parallel_size ({self.dp_size})"
        )
        self.tp_size = self.config.tensor_parallel_size // self.dp_size

    def _get_request_payload(self, rollout_state: RolloutState) -> dict:
        """Build the chat-completions request body for one generation
        request."""
        sample_params = rollout_state.sample_params
        payload: dict[str, Any] = {
            "model": self.config.model_path,
            "messages": rollout_state.message,
            "stream": sample_params.stream,
        }

        if rollout_state.tools is not None:
            payload["tools"] = rollout_state.tools
        if rollout_state.tool_choice is not None:
            payload["tool_choice"] = rollout_state.tool_choice

        # vLLM-Ascend (USE_TOKEN_IN=1) accepts explicit input_ids; partial-rollout
        # replay passes the request prefix via rollout_state.tokens.
        if rollout_state.tokens is not None:
            payload["input_ids"] = rollout_state.tokens
        elif "train_prompt_ids" in rollout_state.extra_fields:
            payload["input_ids"] = rollout_state.extra_fields["train_prompt_ids"]

        if "image_data" in rollout_state.extra_fields:
            image_data = rollout_state.extra_fields["image_data"]
            assert isinstance(payload["messages"], list), "image_data requires messages to be a list"
            # message 在 Attempt 与源模板间只读共享；请求改写必须落在新的列表和字典上。
            messages = []
            image_index = 0
            for message in payload["messages"]:
                if not isinstance(message, dict) or message.get("role") != "user":
                    messages.append(message)
                    continue
                new_content = []
                for content_part in message.get("content", []):
                    if isinstance(content_part, dict) and content_part.get("type") == "image_url":
                        image_url = dict(content_part["image_url"])
                        image_url["url"] = f"file://{image_data[image_index]}"
                        image_url.pop("image_wh", None)
                        content_part = {**content_part, "image_url": image_url}
                        image_index += 1
                    new_content.append(content_part)
                messages.append({**message, "content": new_content})
            payload["messages"] = messages
            assert image_index == len(image_data), f"Expected {len(image_data)} images, but processed {image_index}."

        vllm_sample_params = self._transform_sample_params(sample_params.model_dump())
        vllm_sample_params["return_routed_experts"] = (
            self.enable_return_routed_experts and sample_params.return_routed_experts
        )
        payload.update(vllm_sample_params)
        return payload

    async def _create_request(
        self,
        url: str,
        prompt: Union[str, List[Dict[str, Any]]] | None,
        input_ids: List[int] | None,
        tools: List,  # reserved for agent tool use
        tool_choice: str,  # reserved for agent tool use
        sample_params: dict,
        extra_params: dict,
        extra_info: dict,
    ):
        stream = extra_params["stream"]
        headers = {"Content-Type": "application/json"}

        if "image_data" in extra_info:
            if not isinstance(prompt, list):
                raise ValueError("image_data requires prompt to be a list of messages")

            image_index = 0
            for message in prompt:
                if not isinstance(message, dict):
                    continue
                if message.get("role") == "user":
                    new_content = []
                    for content_part in message.get("content", []):
                        if not isinstance(content_part, dict):
                            new_content.append(content_part)
                            continue
                        if content_part.get("type") == "image_url":
                            content_part["image_url"]["url"] = f"file://{extra_info['image_data'][image_index]}"
                            content_part["image_url"].pop("image_wh", None)
                            image_index += 1
                            new_content.append(content_part)
                        else:
                            new_content.append(content_part)

                    message["content"] = new_content

            assert image_index == len(extra_info["image_data"]), (
                f"Expected {len(extra_info['image_data'])} images, but processed {image_index}."
            )

        payload = {
            "model": self.config.model_path,
            "messages": prompt,
            "stream": stream,
        }
        if "train_prompt_ids" in extra_info:
            payload["input_ids"] = extra_info["train_prompt_ids"]

        vllm_sample_params = self._transform_sample_params(sample_params, extra_params)
        vllm_sample_params["return_routed_experts"] = self.enable_return_routed_experts and sample_params.get(
            "return_routed_experts", False
        )
        payload.update(vllm_sample_params)

        return await self._safe_post_request(url, headers, payload)

    def _transform_sample_params(self, sample_params: Dict, extra_params: Dict = {}):
        import copy

        vllm_sample_params = copy.deepcopy(sample_params)
        if extra_params:
            vllm_sample_params.update(extra_params)
        if "stops" in vllm_sample_params:
            vllm_sample_params["stop"] = vllm_sample_params.pop("stops")
        if "no_stop_trim" in vllm_sample_params:
            vllm_sample_params["include_stop_str_in_output"] = vllm_sample_params.pop("no_stop_trim")
        if "top_logprobs" in vllm_sample_params and "return_logprob" in vllm_sample_params:
            vllm_sample_params["logprobs"] = vllm_sample_params.pop("return_logprob")
        return vllm_sample_params

    def get_logprobs(self, input_ids, sampling_params):
        pass

    def sleep(self, level=1):
        url = f"{self.server_url}/{self.endpoints['sleep']}"
        headers = {"Content-Type": "application/json"}
        params = {}
        params["level"] = level
        response = requests.post(url, headers=headers, params=params)
        assert response.status_code == 200, response.status_code
        return response.text

    def wake_up(self, tags: List[str] | None = None):
        url = f"{self.server_url}/{self.endpoints['wake_up']}"
        headers = {"Content-Type": "application/json"}
        params = {}
        if tags is not None:
            params["tags"] = tags
        response = requests.post(url, headers=headers, params=params)
        assert response.status_code == 200, response.status_code
        return response.text

    def pause_generation(self):
        self.receive_abort_request.set()

    def continue_generation(self):
        # 恢复生成时必须清掉上一轮 abort 标志，否则新请求会在发送前被本地直接标成 ABORTED。
        self.receive_abort_request.clear()

    def onload_weights(self):
        """Onloads the model weights by waking up the model."""
        return self.wake_up(tags=["weights"])

    def onload_kvcache(self):
        """Onloads the KV cache by waking up the model."""
        return self.wake_up(tags=["kv_cache"])

    def offload(self):
        """Offloads the model weights and KV cache."""
        return self.sleep(level=2)

    def reset_prefix_cache(self, tags: List[str] | None = None):
        raise NotImplementedError("The 'reset_prefix_cache' API is not yet implemented in the vLLM server.")

    async def _decode_routed_experts(self, routed_experts: Any):
        raise NotImplementedError

    def _transform_rollout_config_to_server_configs(self) -> Namespace:
        # use vllm FlexibleArgumentParser to parse the config
        # and return the args as the default server config
        # vllm server_args: vllm/vllm/engine/arg_utils.py
        parser = FlexibleArgumentParser(description="vLLM OpenAI-Compatible RESTful API server.")
        parser = make_arg_parser(parser)
        args_ = parser.parse_args([])

        args = {}
        args["host"] = self.host
        args["port"] = self.server_port
        args["api_key"] = self.api_keys
        args["api_keys"] = self.api_keys
        args["model"] = self.config.model_path
        args["log_level"] = "info"
        args["data_parallel_size"] = self.dp_size
        args["tensor_parallel_size"] = self.tp_size
        args["enable_expert_parallel"] = False

        args["distributed_executor_backend"] = "ray"
        args["max_model_len"] = self.config.context_length
        args["enforce_eager"] = False
        args["enable_sleep_mode"] = True
        args["worker_extension_cls"] = "xtuner.v1.rl.rollout.vllm.WorkerWrap"
        args["trust_remote_code"] = True
        args["enable_prefix_caching"] = self.config.enable_prefix_caching
        args["allowed_local_media_path"] = "/"
        args["mm_processor_cache_gb"] = 0
        args["max_num_batched_tokens"] = 4096
        args["max_num_seqs"] = self.config.rollout_max_batch_size_per_instance // self.dp_size
        args["block_size"] = 128
        args["gpu_memory_utilization"] = self.config.gpu_memory_utilization
        args["compilation_config"] = {
            "cudagraph_capture_sizes": [16, 12, 8, 4, 2, 1],
            "cudagraph_mode": "FULL_DECODE_ONLY",
        }
        args["additional_config"] = {"enable_cpu_binding": True, "weight_nz_mode": 0}
        args["limit_mm_per_prompt"] = {"image": 10, "video": 0}
        args["enable_log_requests"] = False
        args["uvicorn_log_level"] = "error"
        assert self.server_launch_spec is not None
        env = {
            "VLLM_VERSION": "0.11.0",
            "TASK_QUEUE_ENABLE": "0",
            "CPU_AFFINITY_CONF": "2",
            "VLLM_USE_V1": "1",
            "VLLM_RAY_PER_WORKER_GPUS": "0.1",
            "VLLM_RAY_BUNDLE_INDICES": ",".join(map(str, self.server_launch_spec.placement_group_bundle_idxs)),
            "VLLM_MONITOR": "1",
            "VLLM_ACCU_MONITOR": "0",
            "CUSTOM_SCHEDULE_KV_LIMIT": "0.9",
            "HCCL_BUFFSIZE": "512",
            "VLLM_ASCEND_ENABLE_FLASHCOMM1": "0",
            "SHM_BARRIER": "true",
            "USE_TOKEN_IN": "1",
            "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
            "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
            "HCCL_CONNECT_TIMEOUT": "7200",
            "HCCL_OP_EXPANSION_MODE": "AIV",
            "INTERNS1_VIT_USE_TP": "1",
            "VLLM_ASCEND_ENABLE_TOPK_TOPP_OPTIMIZATION": "1",
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_ASCEND_ENABLE_NZ": "0",
        }

        # Apply extra_rollout_config overrides for vLLM parameters (prefix: "vllm_")
        extra_cfg = getattr(self.config, "extra_rollout_config", None) or {}
        for key, value in extra_cfg.items():
            if key.startswith("vllm_"):
                real_key = key[5:]
                args[real_key] = value

        args_.__dict__.update(args)
        validate_parsed_serve_args(args_)

        return Namespace(
            args=args_,
            env=env,
            api_key=self.api_keys,
            api_keys=self.api_keys,
            ray_runtime_env={"env_vars": env},
        )

    async def _safe_handle_response(self, rollout_state: RolloutState, http_response) -> RolloutState:
        if rollout_state.sample_params.stream:
            return await self._handle_stream_response(rollout_state, http_response)
        return await self._handle_non_stream_response(rollout_state, http_response)

    async def _handle_stream_response(self, rollout_state: RolloutState, response) -> RolloutState:
        raise NotImplementedError

    async def _handle_non_stream_response(self, rollout_state: RolloutState, response) -> RolloutState:
        uid = rollout_state.rollout_id or rollout_state.group_id
        sample_params = rollout_state.sample_params
        last_token_ids: list[int] = []
        last_logprobs: list[float] = []
        routed_experts = None
        should_return_routed_experts = self.enable_return_routed_experts and sample_params.return_routed_experts

        response_json = response.json()
        response_choice = response_json["choices"][0]
        if response_choice.get("logprobs") is not None:
            last_token_ids = response_choice.get("token_ids", response_json.get("token_ids", []))
            last_logprobs = [
                item["logprob"] for item in response_choice["logprobs"].get("content", []) if "logprob" in item
            ]
            assert len(last_token_ids) == len(last_logprobs)
            assert len(last_token_ids) <= sample_params.max_tokens, (
                f"Generation length exceeds limit: generated {len(last_token_ids)}, limit {sample_params.max_tokens}"
            )

        last_trajectory = response_choice["message"].get("content") or ""
        finish_reason = response_choice.get("finish_reason")
        if finish_reason == "abort" and self.receive_abort_request.is_set() is False:
            self.receive_abort_request.set()
            self.logger.info(f"Setting receive_abort_request to True for rank {self.rank}")

        route_block_hashes = None
        if should_return_routed_experts:
            routed_experts = response_choice.get("routed_experts", response_json.get("routed_experts"))
            if routed_experts is not None:
                if isinstance(routed_experts, str):
                    import base64

                    data = base64.b64decode(routed_experts)
                    routed_experts = ray.cloudpickle.loads(data)
                if not isinstance(routed_experts, ray.ObjectRef):
                    routed_experts = np.asarray(routed_experts)
                    route_block_hashes = await asyncio.to_thread(compute_route_block_hashes, routed_experts)
                    routed_experts = ray.put(routed_experts)

        rollout_status = update_status_from_finish_reason(finish_reason)
        if rollout_status == Status.COMPLETED:
            validation_errors = []
            if sample_params.return_token_ids and len(last_token_ids) == 0:
                validation_errors.append("empty response_ids")
            if sample_params.return_logprob and len(last_logprobs) == 0:
                validation_errors.append("missing logprobs")
            if not last_trajectory:
                validation_errors.append("empty response text")
            if should_return_routed_experts and routed_experts is None:
                validation_errors.append("missing routed_experts")

            if validation_errors:
                error_msg = f"Incomplete rollout data for request {uid}: {', '.join(validation_errors)}"
                self.logger.error(f"{error_msg}. Raw response: {response_json}")
                rollout_state.status = Status.FAILED
                rollout_state.error_msg = error_msg
                return rollout_state

        rollout_state.response = last_trajectory
        rollout_state.response_ids = last_token_ids if len(last_token_ids) > 0 else None
        rollout_state.logprobs = last_logprobs if len(last_logprobs) > 0 else None
        rollout_state.routed_experts = routed_experts
        rollout_state.route_block_hashes = route_block_hashes
        rollout_state.finish_reason = finish_reason
        rollout_state.status = rollout_status

        return rollout_state

    def _request_server_terminate(self) -> bool:
        self.logger.warning("VLLM server does not support terminate request, will directly kill the process.")
        return True
