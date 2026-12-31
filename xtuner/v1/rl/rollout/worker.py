import asyncio
import copy
import json
import multiprocessing
import os
import threading
import time
import traceback
from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, List, Literal, Mapping, Optional, Union, cast

import httpx
import ray
import requests  # type: ignore[import-untyped]
from cyclopts import Group, Parameter
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from typing_extensions import Annotated

from transformers import AutoTokenizer, PretrainedConfig
from xtuner.v1.data_proto.rl_data import (
    RolloutState,
    SampleParams,
    Status,
    update_status_from_finish_reason,
)
from xtuner.v1.rl.trace.rollout_api import (
    trace_rollout_endpoint,
)
from xtuner.v1.rl.utils import (
    AutoAcceleratorWorkers,
    CPUResourcesConfig,
    SingleAcceleratorWorker,
    free_object_refs,
    get_eos_token,
    register_cpu_resources,
)
from xtuner.v1.rl.utils.misc import validate_image_only_rollout
from xtuner.v1.utils import get_logger
from xtuner.v1.utils.httpx_utils import HttpRequestErrorType, HttpRequestResult

from .constants import ROLLOUT_HTTP_MAX_CONNECTIONS, ROLLOUT_RAY_GENERATE_MAX_CONCURRENCY
from .cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from .health_manager import ROLLOUT_RAY_GET_TIMEOUT
from .rollout_topology import RolloutTopology, ServerLaunchSpec
from .session_routing import DEFAULT_SESSION_HTTP_MAX_BODY_BYTES
from .session_server import SessionServerActor
from .utils import PartialRolloutHandler, merge_incremental_routed_experts, routed_expert_row_count


SSM_PREFIX_CACHE_FIELDS = (
    "prefill_save_alignment",
    "prefill_save_last_only",
    "prefix_cache_decode_save_first",
    "prefix_cache_decode_state_interval",
    "prefix_cache_state_budget",
)


def normalize_store_options(value: Any) -> dict[str, Any]:
    """Copy and validate the RL Store connector options.

    Args:
        value (Any): Connector extra options, or None for defaults.

    Returns:
        dict[str, Any]: A fresh options mapping with weight versioning enabled.
    """
    if value is None:
        options: dict[str, Any] = {}
    elif isinstance(value, dict):
        options = value.copy()
    else:
        raise TypeError("kv_connector_extra_config must be a dict or None")
    if options.get("rl_weight_versioning", True) is not True:
        raise ValueError("RL Store requires rl_weight_versioning=True")
    options["rl_weight_versioning"] = True
    return options


if TYPE_CHECKING:
    from ray.util.placement_group import PlacementGroup


infer_group = Group("inference", help="Inference worker configuration.")
ROLLOUT_CONCURRENCY_GROUP_GENERATE = "generate"
ROLLOUT_CONCURRENCY_GROUP_SESSION_SETTLE = "session_settle"
ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS = {
    ROLLOUT_CONCURRENCY_GROUP_GENERATE: ROLLOUT_RAY_GENERATE_MAX_CONCURRENCY,
    ROLLOUT_CONCURRENCY_GROUP_SESSION_SETTLE: ROLLOUT_RAY_GENERATE_MAX_CONCURRENCY,
}


@dataclass(frozen=True)
class RolloutWorkerInitResult:
    """Result returned by RolloutWorker.init() after its server starts."""

    rank: int
    server_url: str
    session_url: str | None


def get_rollout_worker_base_cls(config: "RolloutConfig") -> type["RolloutWorker"]:
    if config.rollout_backend == "lmdeploy":
        from .lmdeploy import LMDeployWorker

        return LMDeployWorker
    elif config.rollout_backend == "vllm":
        from .vllm import vLLMWorker

        return vLLMWorker
    elif config.rollout_backend == "sglang":
        from .sglang import SGLangWorker

        return SGLangWorker
    else:
        raise NotImplementedError(
            f"Rollout backend is not supported: {config.rollout_backend}. "
            "Please set XTUNER_USE_LMDEPLOY or XTUNER_USE_VLLM or XTUNER_USE_SGLANG environment variable."
        )


PositiveBytes = Annotated[int, Field(strict=True, gt=0)]


class RolloutConfig(BaseModel):
    """Rollout worker configuration for XTuner.

    This class defines comprehensive configuration parameters for rollout workers in XTuner,
    supporting multiple inference backends with distributed computing and optimization features.

    Args:
        env (str): Environment variables for the rollout worker. Defaults to "".
        backend (str): Backend framework ('vllm', 'lmdeploy', etc.). Defaults to "lmdeploy".
        model_path (str | Path): Path to the inference model.
        model_name (str): Model name for the backend engine.
        tokenizer_path (str): Path to the model tokenizer. Defaults to "".
        api_key (Optional[Union[List[str], str]]): API keys for rollout service. Supports single key or
            list of keys. Defaults to None.
        gpus_per_node (int): Number of GPUs per node. Defaults to 8.
        dtype (str): Model data type ('bfloat16', 'float16', 'int8'). Defaults to "bfloat16".
        gpu_memory_utilization (float): GPU memory utilization ratio. Defaults to 0.85.
        random_seed (int): Random seed for reproducible generation. Defaults to 1024.
        rollout_cross_node_comm (bool): Enable cross-node communication. Defaults to False.
        weight_update_host (Optional[str]): Host used by train rank 0 to initialize the external NCCL weight update
            group. Defaults to None.
        weight_update_port (Optional[int]): Port used by train rank 0 to initialize the external NCCL weight update
            group. Defaults to 30000.
        weight_transport_type (Optional[str]): Transport path used to update rollout weights from training workers.
            Supported values are "ipc" and "checkpoint_engine" for colocated mode, "nccl" for disaggregated mode. If not set, "ipc" will use in colocate and "nccl" will use in disaggregated. "checkpoint_engine" is currently supported only by the SGLang rollout backend in colocated mode. Defaults to None.
        checkpoint_name_prefix (str): Prefix used for Checkpoint Engine checkpoint names registered in the
            ParameterServer. Defaults to "xtuner-rl".
        checkpoint_engine_timeout (float): Timeout in seconds for Checkpoint Engine rollout weight update requests.
            Defaults to 300.0.
        checkpoint_engine_sync_after_register (bool): Whether to explicitly synchronize the accelerator after
            registering a checkpoint into Checkpoint Engine. Defaults to True.
        rollout_max_batch_size_per_instance (int): Maximum batch size for the rollout worker. If not set, it
            will be determined automatically based on `context_length`. Defaults to 512.
        allow_over_concurrency_ratio (float): Deprecated compatibility option. Rollout runtime concurrency is
            controlled by fixed caps in xtuner.v1.rl.rollout.constants. Defaults to 1.2.
        tensor_parallel_size (int): GPUs per inference engine (tensor parallelism). Defaults to 1.
        expert_parallel_size (int): Experts per inference engine (expert parallelism). Defaults to 1.
        enable_chunked_prefill (bool): Enable chunked prefill for memory efficiency. Defaults to False.
        chunked_prefill_size (int): Chunk size for prefill operations. Defaults to 128.
        skip_load_weights (bool): Skip weight loading for rollout worker. Defaults to False.
        rollout_timeout (float): Timeout duration in seconds for rollout requests. Defaults to 1200.0.
        session_server_timeout (float): Timeout duration in seconds for SessionServer requests forwarded to rollout
            workers. Defaults to 1200.0.
        session_http_max_body_bytes (int): Maximum inference request body size in bytes for SessionServer
            and the affinity router. Defaults to 16 MiB.
        trace_store_matcher (Literal["strict", "claude_code"]): MessageMatcher alias used by the shared
            RolloutTraceStore for prefix matching and rollback. Defaults to "strict".
        context_length (int): Context length for the rollout worker.
        launch_server_method (Literal["ray", "multiprocessing"]): Server launch method. Defaults to "ray".
        system_prompt (Optional[str]): System prompt to guide generation behavior. Defaults to None.
        extra_rollout_config (Optional[dict]): Backend-specific configurations using engine prefixes
            (e.g., 'vllm_enable_chunked_prefill', 'lmdeploy_max_batch_size'). Defaults to empty dict.

    **Examples:**

    Example configuration with LMDeploy backend::

        config = RolloutConfig(
            env="test_env",
            model_path="Qwen/Qwen3-8B",
            model_name="Qwen3-8B",
            tensor_parallel_size=2,
            gpu_memory_utilization=0.6,
            gpus_per_node=8,
            backend="lmdeploy",
        )
    """

    model_config = ConfigDict(extra="forbid")

    # base config
    env: Annotated[
        str,
        Parameter(group=infer_group, help="Environment variables to set for the rollout."),
    ] = ""
    device: Annotated[str, Parameter(group=infer_group, help="Device to be used for the rollout worker.")] = "GPU"
    model_path: Annotated[str | Path, Parameter(group=infer_group, help="Path to the SGLang model.")]
    model_name: Annotated[
        str | None, Parameter(group=infer_group, help="Name of the model to be used in the LMDeploy.")
    ] = None
    tokenizer_path: Annotated[
        str | None, Parameter(group=infer_group, help="Path to the tokenizer for the model.")
    ] = None
    api_key: Annotated[
        Optional[Union[List[str], str]],
        Parameter(
            group=infer_group,
            help="API keys for the rollout service. Can be a single key or a list of keys.",
        ),
    ] = None
    gpus_per_node: Annotated[int, Parameter(group=infer_group, help="Number of GPUs allocated per node.")] = 8
    dtype: Annotated[
        str,
        Parameter(group=infer_group, help="Data type for the model, e.g., 'bfloat16', 'float16', 'int8'."),
    ] = "bfloat16"
    gpu_memory_utilization: Annotated[
        float, Parameter(group=infer_group, help="GPU memory utilization for the rollout worker.")
    ] = 0.85
    random_seed: Annotated[int, Parameter(group=infer_group, help="Random seed for the rollout worker.")] = 1024
    # distributed config
    rollout_cross_node_comm: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Whether to enable cross-node communication for the rollout worker.",
        ),
    ] = False
    dist_port_base: Annotated[
        int,
        Parameter(
            group=infer_group,
            help="Base port number for distributed communication among rollout workers.",
        ),
    ] = 25000
    weight_transport_type: Annotated[
        Optional[str],
        Parameter(
            group=infer_group,
            help=(
                "Transport path used to update rollout weights from training workers. "
                "Supported values: 'ipc' for colocated in-process transfer, 'nccl' for disaggregated GPU-to-GPU "
                "transfer, and 'checkpoint_engine' for SGLang rollout workers that fetch sharded checkpoints "
                "from Checkpoint Engine ParameterServer instances. Defaults to None."
            ),
        ),
    ] = None
    weight_update_host: Annotated[
        Optional[str],
        Parameter(
            group=infer_group,
            help=(
                "Host used by train rank 0 to initialize the external NCCL weight update group. "
                "Only used for NCCL weight update."
            ),
        ),
    ] = None
    weight_update_port: Annotated[
        Optional[int],
        Parameter(
            group=infer_group,
            help=(
                "Port used by train rank 0 to initialize the external NCCL weight update group. "
                "Only used for NCCL weight update."
            ),
        ),
    ] = 30000
    checkpoint_name_prefix: Annotated[
        str,
        Parameter(
            group=infer_group,
            help="Prefix used for Checkpoint Engine checkpoint names.",
        ),
    ] = "xtuner-rl"
    checkpoint_engine_timeout: Annotated[
        float,
        Parameter(
            group=infer_group,
            help="Timeout in seconds for Checkpoint Engine rollout weight update requests.",
        ),
    ] = 300.0
    checkpoint_engine_sync_after_register: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help=(
                "Whether to explicitly synchronize the accelerator after registering a checkpoint into "
                "Checkpoint Engine."
            ),
        ),
    ] = True
    rollout_max_batch_size_per_instance: Annotated[
        Optional[int],
        Parameter(
            group=infer_group,
            help="Maximum batch size for the rollout worker. If not set, it will be determined automatically based on the model and GPU memory.",
        ),
    ] = None
    allow_over_concurrency_ratio: Annotated[
        float,
        Parameter(
            group=infer_group,
            help=(
                "Deprecated compatibility option. Rollout runtime concurrency is controlled by fixed caps in "
                "xtuner.v1.rl.rollout.constants."
            ),
        ),
    ] = 1.2
    tensor_parallel_size: Annotated[
        int,
        Parameter(
            group=infer_group,
            help="Number of GPUs allocated for each inference engine in the rollout worker.",
        ),
    ] = 1
    data_parallel_size: Annotated[
        int,
        Parameter(
            group=infer_group,
            help="Number of GPUs allocated for processing data batches in parallel (Data Parallelism).",
        ),
    ] = 1
    expert_parallel_size: Annotated[
        int,
        Parameter(
            group=infer_group,
            help="Number of experts allocated for each inference engine in the rollout worker.",
        ),
    ] = 1
    # optimization config
    enable_chunked_prefill: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Whether to enable chunked prefill for the rollout worker.",
        ),
    ] = False
    chunked_prefill_size: Annotated[
        int,
        Parameter(
            group=infer_group,
            help="Chunked prefill size for the rollout worker.",
        ),
    ] = 128
    skip_load_weights: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Whether to skip loading weights for the rollout worker.",
        ),
    ] = False
    enable_return_routed_experts: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Whether to enable returning routed experts for the rollout worker.",
        ),
    ] = False
    launch_server_method: Annotated[
        Literal["ray", "multiprocessing"],
        Parameter(
            group=infer_group,
            help="Method to launch the rollout server, either 'ray' or 'multiprocessing'.",
        ),
    ] = "ray"
    rollout_timeout: Annotated[
        float,
        Parameter(
            group=infer_group,
            help="Timeout duration (in seconds) for rollout requests.",
        ),
    ] = 1200.0
    session_server_timeout: Annotated[
        float,
        Parameter(
            group=infer_group,
            help="Timeout duration (in seconds) for SessionServer requests forwarded to rollout workers.",
        ),
    ] = 1200.0
    session_http_max_body_bytes: Annotated[
        PositiveBytes,
        Parameter(group=infer_group, help="Maximum request body size in bytes for the rollout session HTTP servers."),
    ] = DEFAULT_SESSION_HTTP_MAX_BODY_BYTES
    trace_store_matcher: Annotated[
        Literal["strict", "claude_code"],
        Parameter(
            group=infer_group,
            help="MessageMatcher alias used by the shared RolloutTraceStore for prefix matching and rollback.",
        ),
    ] = "strict"
    cross_weight_update_rollout: Annotated[
        CrossWeightUpdateRolloutConfig | None,
        Parameter(
            group=infer_group,
            help="Allow live Agent rollouts to continue across model weight updates; checkpoints do not save live Agent state.",
        ),
    ] = None
    context_length: Annotated[
        Optional[int],
        Parameter(
            group=infer_group,
            help="Context length for the rollout worker.",
        ),
    ] = None
    enable_float8: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Whether to enable float8 quantization for the rollout worker.",
        ),
    ] = False
    extra_rollout_config: Annotated[
        dict,
        Parameter(
            group=infer_group,
            help='Extra configuration for different rollout worker. vllm parameters will start with prefix "vllm", etc.',
        ),
    ] = {}
    max_retry_per_worker: Annotated[
        Optional[int],
        Parameter(
            group=infer_group,
            help="Maximum number of retries per rollout worker before deactivation.",
        ),
    ] = None
    max_retry_per_sample: Annotated[
        int,
        Parameter(
            group=infer_group,
            help="Maximum number of retries per sample before marking it as failed.",
        ),
    ] = 1
    max_prefill_token_num: Annotated[
        Optional[int],
        Parameter(
            group=infer_group,
            help="The number of tokens each iteration during prefill.",
        ),
    ] = None
    router_n_groups: Annotated[
        Optional[int],
        Parameter(
            group=infer_group,
            help="The number of groups in MoE model with group router, e.g. Intern-S1-Pro.",
        ),
    ] = None
    fp32_lm_head: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Use float32 for language model head.",
        ),
    ] = False
    enable_prefix_caching: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Whether to enable prefix caching for the rollout worker.",
        ),
    ] = False
    prefill_save_alignment: Annotated[
        int, Parameter(group=infer_group, help="LMDeploy SSM prefill checkpoint alignment in tokens.")
    ] = 64
    prefix_cache_state_budget: Annotated[
        int,
        Parameter(
            group=infer_group,
            help=(
                "Extra LMDeploy SSM state-cache slots reserved for prefix-cache checkpoints. "
                "Only used by the LMDeploy PyTorch backend."
            ),
        ),
    ] = 0
    prefix_cache_decode_save_first: Annotated[
        bool,
        Parameter(group=infer_group, help="Save the first safe LMDeploy SSM decode checkpoint after each prompt."),
    ] = True
    prefix_cache_decode_state_interval: Annotated[
        int,
        Parameter(
            group=infer_group,
            help=(
                "Token interval for LMDeploy SSM decode-state prefix-cache checkpoints. "
                "Only used by the LMDeploy PyTorch backend."
            ),
        ),
    ] = 1024
    prefill_save_last_only: Annotated[
        bool, Parameter(group=infer_group, help="Save only the last safe LMDeploy SSM checkpoint of each prefill.")
    ] = True
    worker_log_dir: Annotated[Path, Parameter(help="Directory to save worker logs.")] = Path.cwd() / "work_dir"
    health_check_interval_seconds: Annotated[
        float,
        Parameter(
            group=infer_group,
            help="Interval in seconds between rollout worker health checks.",
        ),
    ] = 30.0
    # LMDeploy /health returns an EngineHealthMonitor snapshot. The monitor's
    # backend probe timeout defaults to 10s and its poll interval defaults to
    # 12s, so XTuner's HTTP read timeout needs to be longer than 10s to avoid
    # turning a slow but informative /health response into a client-side
    # timeout.
    health_check_timeout_seconds: Annotated[
        float,
        Parameter(
            group=infer_group,
            help=(
                "HTTP timeout in seconds for rollout worker health check requests. "
                "The default is longer than LMDeploy's 10s backend health probe timeout."
            ),
        ),
    ] = 15.0
    health_check_failure_threshold: Annotated[
        int,
        Parameter(
            group=infer_group,
            help="Number of consecutive health check failures required before marking a worker inactive.",
        ),
    ] = 3
    session_affinity: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Pin external HTTP sessions to one concrete DP SessionServer through an in-job affinity router.",
        ),
    ] = False
    enable_proxy: Annotated[
        bool,
        Parameter(
            group=infer_group,
            help="Register rollout session servers to routed API proxy and keep registrations in sync with health.",
        ),
    ] = False
    routed_proxy_url: Annotated[
        str,
        Parameter(
            group=infer_group,
            help="Routed API proxy base URL used to validate proxy chat completions after registration.",
        ),
    ] = ""
    routed_proxy_admin_url: Annotated[
        str,
        Parameter(
            group=infer_group,
            help="Routed API proxy admin base URL used for model registration and deletion.",
        ),
    ] = ""

    @property
    def rollout_backend(self) -> str:
        backend = ""
        if os.environ.get("XTUNER_USE_SGLANG", "0") == "1":
            backend = "sglang"
        elif os.environ.get("XTUNER_USE_VLLM", "0") == "1":
            backend = "vllm"
        elif os.environ.get("XTUNER_USE_LMDEPLOY", "0") == "1":
            backend = "lmdeploy"

        assert backend in ["sglang", "vllm", "lmdeploy"], (
            f"Unsupported rollout backend: {backend}. Please set XTUNER_USE_SGLANG, XTUNER_USE_VLLM, or XTUNER_USE_LMDEPLOY to 1."
        )
        return backend

    @property
    def num_gpus_per_engine(self) -> int:
        return self.expert_parallel_size if self.expert_parallel_size > 1 else self.tensor_parallel_size

    @property
    def is_shared_rl_store_enabled(self) -> bool:
        """Whether rollout instances coordinate a common Store version."""
        transfer = (self.extra_rollout_config or {}).get("lmdeploy_kv_transfer_config")
        raw = (
            transfer.get("kv_connector_extra_config")
            if isinstance(transfer, dict)
            else getattr(transfer, "kv_connector_extra_config", None)
        )
        return bool(normalize_store_options(raw).get("rl_share_across_engines", False))

    def model_post_init(self, __context: Any) -> None:
        for name in SSM_PREFIX_CACHE_FIELDS:
            if f"lmdeploy_{name}" in (self.extra_rollout_config or {}):
                raise ValueError(f"Use top-level RolloutConfig.{name}, not extra_rollout_config['lmdeploy_{name}']")
        default_allow_over_concurrency_ratio = type(self).model_fields["allow_over_concurrency_ratio"].default
        if self.allow_over_concurrency_ratio != default_allow_over_concurrency_ratio:
            get_logger().warning(
                "rollout_config.allow_over_concurrency_ratio is deprecated and no longer controls runtime "
                "rollout concurrency. The configured value "
                f"{self.allow_over_concurrency_ratio} will be ignored; fixed rollout concurrency caps from "
                "xtuner.v1.rl.rollout.constants are used instead."
            )

        if self.model_name is None:
            model_name_from_config = None
            config_json_path = Path(self.model_path) / "config.json"
            try:
                with open(config_json_path, encoding="utf-8") as f:
                    config_data = json.load(f)
                    model_name_from_config = config_data.get("model_type")
            except (json.JSONDecodeError, OSError):
                pass
            self.model_name = model_name_from_config or Path(self.model_path).name

        if self.tokenizer_path is None:
            self.tokenizer_path = str(self.model_path)

        if self.device == "NPU":
            self.gpus_per_node = 16

        if self.rollout_backend == "sglang":
            self.launch_server_method = "multiprocessing"
            self.rollout_cross_node_comm = False
        else:
            self.launch_server_method = "ray"
            self.rollout_cross_node_comm = True

        if self.rollout_max_batch_size_per_instance is None:
            assert self.context_length is not None, (
                "context_length must be set if rollout_max_batch_size_per_instance is not provided."
            )
            # TODO(@duanyanhui): Provide better suggestions for different models/input-output lengths
            if self.context_length <= 4096:
                self.rollout_max_batch_size_per_instance = 1024
            elif self.context_length <= 8192:
                self.rollout_max_batch_size_per_instance = 512
            else:
                self.rollout_max_batch_size_per_instance = 128

        if self.max_retry_per_worker is None:
            self.max_retry_per_worker = self.rollout_max_batch_size_per_instance

        self.worker_log_dir.mkdir(parents=True, exist_ok=True)

    def build(self, placement_group: "PlacementGroup"):
        """Build and return a Ray remote RolloutController from this config.

        Args:
            placement_group: The placement group for scheduling RolloutWorker actors.

        Returns:
            A Ray actor handle (proxy) of RolloutController.
        """
        import ray

        from xtuner.v1.rl.rollout.controller import RolloutController
        from xtuner.v1.rl.trace import get_trace_env_vars

        num_workers = 1
        register_cpu_resources(
            name="rollout_controller",
            cpu_resources=CPUResourcesConfig(num_workers=num_workers),
        )
        trace_env_vars = get_trace_env_vars()
        actor_options: dict[str, Any] = {"num_cpus": num_workers}
        if trace_env_vars:
            actor_options["runtime_env"] = {"env_vars": trace_env_vars}
        return (
            ray.remote(
                concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS,
            )(RolloutController)
            .options(**actor_options)
            .remote(self, placement_group)
        )


class RolloutWorker(SingleAcceleratorWorker):
    """Base class for a rollout worker that runs an inference server.

    This class manages the lifecycle of a distributed inference server, including initialization, launching, and
    handling generation requests. It is designed to be subclassed for specific inference backends like LMDeploy, vLLM
    or SGLang.
    """

    supports_routed_experts_start_len: bool = False

    def __init__(
        self,
        config: RolloutConfig,
        rank: int,
        master_addr: str,
        master_port: int,
        world_size: int,
        accelerator: str = "GPU",
    ):
        """Initialize the RolloutWorker.

        Args:
            config (RolloutConfig): The configuration for the rollout.
            rank (int): The rank of this worker in the distributed setup.
            master_addr (str): The address of the Ray master node.
            master_port (int): The port of the Ray master node.
            world_size (int): The total number of workers.
            accelerator (str): The type of accelerator to use.
                Defaults to "GPU".
        """
        self.config = config
        self._default_skip_load_weights = config.skip_load_weights
        self.rank = rank
        self.master_addr = master_addr  # ray master
        self.master_port = master_port
        self.world_size = world_size
        self.accelerator = accelerator
        self.server_func: Callable
        self.endpoints: dict[str, str] = dict()
        self.server_launch_spec: ServerLaunchSpec | None = None
        # Keep this deliberately large so requests do not queue in the
        # RolloutWorker/httpx client; the inference engine owns rollout request
        # scheduling and queueing.
        http_concurrency = ROLLOUT_HTTP_MAX_CONNECTIONS
        limits = httpx.Limits(max_connections=http_concurrency, max_keepalive_connections=100)
        self.client = httpx.AsyncClient(limits=limits, timeout=self.config.rollout_timeout)
        self.server_task = None
        self.server_process: Optional[multiprocessing.Process] = None
        self.session_server_actor: Any | None = None
        self.session_server_url: str | None = None
        self.logger = get_logger(log_dir=config.worker_log_dir, tag="RolloutWorker")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_path, trust_remote_code=True)
        self.check_flag = True  # only print once
        self.enable_return_routed_experts = self.config.enable_return_routed_experts
        if self.rank == 0:
            self.logger.info(f"RolloutConfig:\n{self.config.model_dump_json(indent=2)}")
        eos_token = get_eos_token(self.config.model_path)
        self.logger.info(f"Using eos_token: {eos_token} for model at {self.config.model_path}")
        self.eos_token: List[int] = [eos_token] if isinstance(eos_token, int) else eos_token
        self.receive_abort_request = threading.Event()
        self.serverl_url: str = ""
        self.partial_rollout_handler = PartialRolloutHandler()
        self.enable_partial_rollout: bool = False

    @classmethod
    @abstractmethod
    def build_rollout_topology(
        cls,
        config: RolloutConfig,
        rank_bundle_idx_list: list[tuple[int, int]],
        rank_to_dist_init_addr: Mapping[int, str],
    ) -> RolloutTopology:
        raise NotImplementedError("Concrete rollout worker classes must implement build_rollout_topology().")

    def set_enable_partial_rollout(self, enable: bool) -> None:
        self.enable_partial_rollout = enable

    def _bind_server_launch_spec(self, server_launch_spec: ServerLaunchSpec) -> None:
        if server_launch_spec.worker_rank != self.rank:
            raise ValueError(
                f"Server launch spec rank={server_launch_spec.worker_rank} does not match worker rank={self.rank}."
            )
        self.server_launch_spec = server_launch_spec

    def init(self, server_launch_spec: ServerLaunchSpec) -> RolloutWorkerInitResult:
        """Bind the worker launch spec and initialize the rollout server."""
        self._bind_server_launch_spec(server_launch_spec)
        return self._init_server()

    def reinit(self) -> RolloutWorkerInitResult:
        """Reinitialize the rollout server using the previously bound launch
        spec."""
        return self._init_server()

    def _init_server(self) -> RolloutWorkerInitResult:
        """Initialize the worker and launch the server.

        Returns:
            Startup result containing rank, server URL, and session URL.
        """
        if self.server_launch_spec is None:
            raise RuntimeError("Rollout worker must bind a server launch spec before starting server.")
        self.receive_abort_request.clear()
        self._launch_server()
        self._start_session_server()
        return RolloutWorkerInitResult(
            rank=self.rank,
            server_url=self.server_url,
            session_url=self.session_server_url,
        )

    def set_skip_load_weights(self, skip_load_weights: bool) -> None:
        self.config = self.config.model_copy(update={"skip_load_weights": skip_load_weights})

    def restore_skip_load_weights(self) -> None:
        self.config = self.config.model_copy(update={"skip_load_weights": self._default_skip_load_weights})

    def init_dist_port(self) -> tuple[int, str]:
        """Initialize distributed communication ports.

        This method initializes four fixed ports for the distributed setup:
        one for distributed communication, one for the inference server, one
        for NCCL, and one for the session server.

        Returns:
            Worker rank and distributed initialization address (host:port).
        """
        local_rank = int(ray.get_runtime_context().get_accelerator_ids()[self.accelerator][0])
        base_port = self.config.dist_port_base + local_rank * 4
        self.host = ray.util.get_node_ip_address()
        self.dist_port = base_port
        self.server_port = base_port + 1
        self.nccl_port = base_port + 2
        self.session_server_port = base_port + 3
        dist_init_addr = f"{self.host}:{self.dist_port}"
        self.server_url = f"http://{self.host}:{self.server_port}"
        return self.rank, dist_init_addr

    def shutdown(self, *, stop_session_server: bool = False):
        """Shut down the worker, its server task, and any child processes."""
        if stop_session_server:
            self._stop_session_server()

        if self.server_task is not None:
            server_task = self.server_task
            self._request_server_terminate()
            ray.cancel(server_task, force=True, recursive=True)
            try:
                ray.get(server_task, timeout=60)
            except ray.exceptions.GetTimeoutError:
                self.logger.warning(f"Worker {self.rank} server task did not stop within shutdown timeout.")
                raise
            except Exception as e:
                self.logger.debug(f"Worker {self.rank} server task stopped after shutdown: {e}")
            self.server_task = None
            return

        if self.server_process is not None:
            import psutil

            try:
                parent = psutil.Process(self.server_process.pid)
            except psutil.NoSuchProcess:
                self.server_process = None
                return
            children = parent.children(recursive=True)
            for child in children:
                child.terminate()
            gone, alive = psutil.wait_procs(children, timeout=5)
            for child in alive:
                child.kill()
            parent.terminate()
            parent.wait(timeout=5)
            self.server_process = None
            self.logger.debug(f"Worker {self.rank} server process and its children terminated.")
            return

    def inject_backend_crash_for_test(self) -> bool:
        """Force-stop the backend server for the immediate-recovery test."""
        if os.environ.get("XTUNER_TEST_IMMEDIATE_RECOVERY", "0") != "1":
            raise RuntimeError("Rollout test fault injection requires XTUNER_TEST_IMMEDIATE_RECOVERY=1.")
        self.logger.warning(
            f"[ImmediateRecoveryExperiment] crashing_backend_server rank={self.rank} url={self.server_url}"
        )

        if self.server_task is not None:
            server_task = self.server_task
            ray.cancel(server_task, force=True, recursive=True)
            try:
                ray.get(server_task, timeout=60)
            except ray.exceptions.GetTimeoutError:
                self.logger.warning(f"Worker {self.rank} server task did not stop within crash timeout.")
                raise
            except Exception as e:
                self.logger.debug(f"Worker {self.rank} server task stopped after injected crash: {e}")
            self.server_task = None
            return True

        if self.server_process is not None:
            import psutil

            try:
                parent = psutil.Process(self.server_process.pid)
            except psutil.NoSuchProcess:
                self.server_process = None
                return True
            children = parent.children(recursive=True)
            for child in children:
                child.kill()
            parent.kill()
            parent.wait(timeout=5)
            self.server_process = None
            self.logger.debug(f"Worker {self.rank} server process and its children killed.")
            return True

        return False

    def _start_session_server(self) -> None:
        """Start the per-worker SessionServer proxy."""
        assert self.server_launch_spec is not None
        if not self.server_launch_spec.accepts_rollout_requests or self.session_server_actor is not None:
            return

        try:
            img_tid = PretrainedConfig.get_config_dict(str(self.config.model_path))[0].get("image_token_id")
        except OSError:
            img_tid = None

        from xtuner.v1.rl.trace import get_trace_env_vars

        options = {}
        trace_env = get_trace_env_vars()
        if trace_env:
            options["runtime_env"] = {"env_vars": trace_env}
        current_pg = ray.util.get_current_placement_group()
        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=current_pg,
            placement_group_capture_child_tasks=False,
            placement_group_bundle_index=self.server_launch_spec.placement_group_bundle_idxs[0],
        )
        self.session_server_actor = (
            ray.remote(SessionServerActor)
            .options(
                scheduling_strategy=scheduling_strategy,
                num_cpus=0,
                **options,
            )
            .remote(
                worker_base_url=self.server_url,
                tokenizer_path=str(self.config.tokenizer_path or self.config.model_path),
                host=self.host,
                port=self.session_server_port,
                request_timeout=self.config.session_server_timeout,
                client_max_size=self.config.session_http_max_body_bytes,
                enable_return_routed_experts=self.enable_return_routed_experts,
                supports_routed_experts_start_len=self.supports_routed_experts_start_len,
                cross_weight_update_rollout=self.config.cross_weight_update_rollout,
                # PyTorch offload drains the engine. A single entrypoint or affinity keeps a pending SID pinned.
                defer_forward_timeouts=(
                    self.config.cross_weight_update_rollout is not None
                    and self.config.health_check_failure_threshold == 0
                    and self.config.rollout_backend == "lmdeploy"
                    and self.config.extra_rollout_config.get("lmdeploy_backend", "pytorch") == "pytorch"
                    and (
                        len(self.server_launch_spec.placement_group_bundle_idxs) == self.world_size
                        or (self.config.enable_proxy and self.config.session_affinity)
                    )
                ),
                observation_dir=str(self.config.worker_log_dir / "observability")
                if self.config.cross_weight_update_rollout is not None
                else None,
                run_id=self.config.model_name,
                multimodal_trace_image_token_id=img_tid if type(img_tid) is int and img_tid >= 0 else None,
                trace_store_matcher=self.config.trace_store_matcher,
            )
        )
        self.session_server_url = ray.get(
            self.session_server_actor.start.remote(),
            timeout=ROLLOUT_RAY_GET_TIMEOUT,
        )
        if self.session_server_url is None:
            raise RuntimeError(
                f"Request-entrypoint rollout worker rank={self.rank} did not start session server during init."
            )

    def get_session_server(self) -> Any | None:
        return self.session_server_actor

    def _stop_session_server(self) -> None:
        if self.session_server_actor is not None:
            try:
                ray.get(self.session_server_actor.stop.remote(), timeout=ROLLOUT_RAY_GET_TIMEOUT)
            finally:
                ray.kill(self.session_server_actor)
                self.session_server_actor = None
            self.session_server_url = None

    async def pause_generation(self):
        """Pause the worker's generation process."""
        self.receive_abort_request.set()
        return await self._send_abort_request()

    async def _send_abort_request(self) -> bool:
        url = f"{self.server_url}/abort_request"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(url, json={"abort_all": True})
            response.raise_for_status()
            return True
        except Exception:
            return False

    def continue_generation(self):
        """Resume the worker's generation process."""
        self.receive_abort_request.clear()

    def check_health(self) -> bool:
        """Check the health of the worker's server.

        Returns:
            bool: True if the server is healthy, False otherwise.
        """
        try:
            headers = {
                "Content-Type": "application/json; charset=utf-8",
                "Authorization": f"Bearer {self.config.api_key}",
            }
            health_url = f"{self.server_url}/{self.endpoints['health_generate']}"
            response = requests.get(
                health_url,
                headers=headers,
                timeout=self.config.health_check_timeout_seconds,
            )
            if response.status_code == 200:
                return True
            health_message = ""
            try:
                payload = response.json()
                if isinstance(payload, dict) and payload.get("message"):
                    health_message = f", message={payload['message']!r}"
            except ValueError:
                pass
            self.logger.warning(
                f"Health check returned non-200 for server {health_url}: "
                f"status_code={response.status_code}{health_message}"
            )
            return False
        except requests.RequestException as e:
            self.logger.error(f"Health check failed for server {self.server_url}: {e}")
            return False

    async def _decode_routed_experts(self, routed_experts: Any) -> Any:
        return routed_experts

    @trace_rollout_endpoint("rollout.worker.generate")
    @ray.method(concurrency_group=ROLLOUT_CONCURRENCY_GROUP_GENERATE)
    async def generate(self, rollout_state: RolloutState) -> RolloutState:
        request_max_tokens = rollout_state.sample_params.max_tokens
        try:
            # TODO(@duanyanhui):
            # 1. support claude format input
            # 2. 需要看下新的输入输出(RolloutState)怎么适配PartialRollout的逻辑，先跑起来
            # 3. 对于流式返回的response先删掉，目前还用不上，等需要的时候再加上

            if self.receive_abort_request.is_set():
                rollout_state.finish_reason = "abort"
                rollout_state.status = Status.ABORTED
                return rollout_state

            uid = rollout_state.rollout_id
            sample_params: SampleParams = rollout_state.sample_params
            if sample_params.return_token_ids:
                endpoint_url = f"{self.server_url}/{self.endpoints['generate']}"
            else:
                endpoint_url = f"{self.server_url}/{self.endpoints['v1/chat/completions']}"

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            }

            rollout_state, payload = self._prepare_request_payload(rollout_state, request_max_tokens)
            max_retries = self.config.max_retry_per_sample

            # 早退逻辑 1：检查是否已被标记为完成
            if rollout_state.status == Status.COMPLETED:
                self.logger.debug(f"Request {uid} is already marked as COMPLETED, skipping generation.")
                return rollout_state

            # 早退逻辑 2：检测输入是否还需要 generation (安全获取变量)
            input_ids = payload.get("input_ids", [])
            payload_max_tokens = cast(int, payload.get("max_tokens"))

            last_id = input_ids[-1] if len(input_ids) > 0 else "None"
            is_max_tokens_zero = payload_max_tokens is not None and payload_max_tokens <= 0
            is_eos_reached = len(input_ids) > 0 and input_ids[-1] in self.eos_token

            if is_max_tokens_zero or is_eos_reached:
                self.logger.debug(
                    f"No generation needed for request {uid}: max_tokens={payload_max_tokens} or last input_id={last_id} is in eos_token."
                )
                finish_reason = "stop" if is_eos_reached else "length"
                # 本轮 rollout 未开始，不需要执行 partial-rollout 拼接。
                rollout_state.finish_reason = finish_reason
                rollout_state.status = Status.COMPLETED
                return rollout_state

            for attempt in range(max_retries + 1):
                is_last_attempt = attempt == max_retries
                http_result = await self._safe_post_request(endpoint_url, headers=headers, payload=payload)

                # Case 1: HTTP Request is Successful
                if http_result.response:
                    # Case 1.1: Valid rollout response
                    rollout_state = await self._safe_handle_response(rollout_state, http_result.response)
                    if self.receive_abort_request.is_set():
                        # A failed response must not become resumable or trigger a retry while paused.
                        if rollout_state.status == Status.FAILED:
                            return rollout_state
                        rollout_state.finish_reason = "abort"
                        rollout_state.status = Status.ABORTED
                        rollout_state.sample_params = rollout_state.sample_params.model_copy(
                            update={"max_tokens": request_max_tokens}
                        )
                        return rollout_state
                    if rollout_state.status == Status.COMPLETED:
                        return rollout_state
                    if rollout_state.status == Status.ABORTED:
                        rollout_state.sample_params = rollout_state.sample_params.model_copy(
                            update={"max_tokens": request_max_tokens}
                        )
                        return rollout_state

                    if is_last_attempt:
                        # Case 1.2: Invalid rollout response and no retries left, so we return FAILED
                        self.logger.warning(
                            f"Invalid rollout response for request {uid} after {max_retries} attempts, marking as FAILED."
                        )
                        rollout_state.status = Status.FAILED
                        rollout_state.error_msg = (
                            rollout_state.error_msg or f"Invalid rollout response after {max_retries} attempts."
                        )
                        return rollout_state

                    # Case 1.3: Invalid rollout response but we have retries left
                    self.logger.warning(
                        f"Invalid rollout response for request {uid}, retrying {attempt + 1}/{max_retries}."
                    )
                    rollout_state, payload = self._prepare_request_payload(
                        rollout_state, request_max_tokens, discard_response=True
                    )
                    await asyncio.sleep(0.1)
                    continue

                # Case 2: Error occurred during HTTP Request
                if http_result.error_type == HttpRequestErrorType.REQUEST_ABORTED:
                    # Case 2.1: The request was aborted due to an signal set by `receive_abort_request`
                    rollout_state.finish_reason = "abort"
                    rollout_state.status = update_status_from_finish_reason("abort")
                    rollout_state.sample_params = rollout_state.sample_params.model_copy(
                        update={"max_tokens": request_max_tokens}
                    )
                    return rollout_state

                if http_result.is_client_error:
                    # Case 2.2: A non-retryable client error occurred (such as 4xx HTTP status)
                    self.logger.warning(
                        f"rollout request {uid} to {http_result.url} was skipped due to client error {http_result.error_type} with {http_result.error_msg}"
                    )
                    rollout_state.error_msg = (
                        f"Client error {http_result.error_type} with message: {http_result.error_msg}"
                    )
                    rollout_state.status = Status.FAILED
                    return rollout_state

                if http_result.is_server_error:
                    # Case 2.3: A non-retryable server error occurred (such as 5xx HTTP status)
                    self.logger.warning(
                        f"rollout request {uid} to {http_result.url} failed due to server error {http_result.error_type} with {http_result.error_msg}"
                    )
                    rollout_state.error_msg = (
                        f"Server error {http_result.error_type} with message: {http_result.error_msg}"
                    )
                    rollout_state.status = Status.FAILED
                    return rollout_state

                # Case 3: Retryable error occurred during HTTP Request
                if http_result.is_retryable:
                    if is_last_attempt:
                        self.logger.warning(
                            f"rollout request {uid} to {http_result.url} failed after {max_retries} attempts due to retryable error {http_result.error_type} with {http_result.error_msg}"
                        )
                        rollout_state.error_msg = f"Request failed after {max_retries} attempts due to retryable error {http_result.error_type} with message: {http_result.error_msg}"
                        rollout_state.status = Status.FAILED
                        return rollout_state

                    self.logger.warning(
                        f"rollout request {uid} to {http_result.url} failed due to retryable error {http_result.error_type} with {http_result.error_msg}, retrying {attempt + 1}/{max_retries}."
                    )
                    rollout_state, payload = self._prepare_request_payload(
                        rollout_state, request_max_tokens, discard_response=True
                    )
                    await asyncio.sleep(0.1)
                    continue

                # Case 4: Unknown error occurred during HTTP Request and stop the rollout
                if http_result.is_unknown_error:
                    raise RuntimeError(
                        f"Unexpected error during rollout request {uid} to {http_result.url}: {http_result.exception}"
                    )
            return rollout_state
        finally:
            if rollout_state.status == Status.FAILED:
                error_msg = rollout_state.error_msg
                status = rollout_state.status
                rollout_state.reset_response()
                rollout_state.status = status
                rollout_state.error_msg = error_msg
                rollout_state.sample_params = rollout_state.sample_params.model_copy(
                    update={"max_tokens": request_max_tokens}
                )

    def _get_routed_experts_start_len(self, rollout_state: RolloutState) -> int:
        if (
            self.supports_routed_experts_start_len
            and self.enable_return_routed_experts
            and rollout_state.sample_params.return_routed_experts
            and rollout_state.sample_params.return_token_ids
            and rollout_state.routed_experts is not None
        ):
            if self.enable_partial_rollout and rollout_state.response_ids:
                # Image placeholders are compressed on the wire; routes use expanded positions.
                prompt_ids = rollout_state.extra_fields.get("train_prompt_ids", rollout_state.prompt_ids)
                return routed_expert_row_count(len(prompt_ids or []) + len(rollout_state.response_ids))
            # Built-in multi-turn loops append tokens; restarting clears routed_experts.
            return rollout_state.extra_fields.get("_r3_retained_num_rows", 0)
        return 0

    def _prepare_request_payload(
        self,
        rollout_state: RolloutState,
        request_max_tokens: int,
        *,
        discard_response: bool = False,
    ) -> tuple[RolloutState, dict]:
        """Prepare rollout state and payload for one generation request.

        Args:
            discard_response: Only used by retry paths. When true, the previous
                request's response is considered incomplete or invalid, so any
                response/logprob/routed-expert state already attached to
                ``rollout_state`` must be discarded before rebuilding the
                payload from the original prompt and the request entry
                ``max_tokens``.
        """
        validate_image_only_rollout(rollout_state)
        if discard_response:
            rollout_state.reset_response()
            rollout_state.extra_fields.pop("_r3_retained_num_rows", None)
            rollout_state.sample_params = rollout_state.sample_params.model_copy(
                update={"max_tokens": request_max_tokens}
            )
            rollout_state.status = Status.INIT
        elif not self.enable_partial_rollout and rollout_state.status == Status.ABORTED:
            # ABORTED samples can be replayed; without partial rollout, rerun from the original prompt.
            rollout_state.reset_response()
            rollout_state.extra_fields.pop("_r3_retained_num_rows", None)
            rollout_state.sample_params = rollout_state.sample_params.model_copy(
                update={"max_tokens": request_max_tokens}
            )
            rollout_state.status = Status.INIT

        if self.enable_partial_rollout:
            rollout_state = self.partial_rollout_handler.preprocess(rollout_state, request_max_tokens)
        return rollout_state, self._get_request_payload(rollout_state)

    def _launch_server(self):
        """Launch the inference server as a separate process or Ray task.

        It waits for the server to become healthy before returning.

        Raises:
            TimeoutError: If the server fails to start within the specified
                timeout.
            Exception: If the server task terminates unexpectedly.
        """
        server_configs = self._transform_rollout_config_to_server_configs()
        timeout = 3600.0  # Increased timeout to 5 minutes for downloading large models
        start_time = time.perf_counter()
        last_log_time = start_time
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {server_configs.api_key}",
        }

        self.logger.info(f"Launch server task on server_url: {self.server_url}")

        # note(@duanyanhui): launch server as multiprocessing for sglang temporarily
        if self.config.launch_server_method == "multiprocessing":
            mp_ctx = multiprocessing.get_context("spawn")
            process = mp_ctx.Process(target=self.server_func, args=(server_configs,))
            process.start()
            self.server_process = process
            time.sleep(60)  # Wait for the server to start
            with requests.Session() as session:
                while time.perf_counter() - start_time < timeout:
                    try:
                        response = session.get(
                            f"{self.server_url}/{self.endpoints['health_generate']}", headers=headers
                        )
                        if response.status_code == 200:
                            return
                    except requests.RequestException as e:
                        self.logger.error(
                            f"can't connect to server url {self.server_url}/{self.endpoints['health_generate']} because {e}"
                        )

                    current_time = time.perf_counter()
                    if current_time - last_log_time >= 15:
                        self.logger.info(
                            f"Waiting for server to start, Elapsed time: {current_time - start_time:.2f}s"
                        )
                        last_log_time = current_time

                    time.sleep(5)
            process.terminate()
            raise TimeoutError("Server failed to start within the timeout period.")
        else:
            # launch the server as ray task
            # so that the lmdeploy backend could get externl pg
            assert self.server_launch_spec is not None
            current_pg = ray.util.get_current_placement_group()
            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=current_pg,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=self.server_launch_spec.placement_group_bundle_idxs[0],
            )
            assert ray.is_initialized()
            ray_kwargs = (
                {"runtime_env": server_configs.ray_runtime_env} if hasattr(server_configs, "ray_runtime_env") else {}
            )
            self.server_task = (
                ray.remote(self.server_func)
                .options(
                    scheduling_strategy=scheduling_strategy,
                    **AutoAcceleratorWorkers.get_pg_options(current_pg),
                    **ray_kwargs,
                )
                .remote(server_configs)
            )

            with requests.Session() as session:
                while time.perf_counter() - start_time < timeout:
                    try:
                        response = session.get(
                            f"{self.server_url}/{self.endpoints['health_generate']}", headers=headers
                        )
                        if response.status_code == 200:
                            return
                    except requests.RequestException:
                        pass

                    try:
                        ray.get(self.server_task, timeout=0.1)
                        raise Exception("Server task terminated unexpectedly.")
                    except ray.exceptions.GetTimeoutError:
                        pass
                    except Exception as e:
                        raise e

                    current_time = time.perf_counter()
                    if current_time - last_log_time >= 15:
                        self.logger.info(
                            f"Waiting for server to start... Elapsed time: {current_time - start_time:.2f}s"
                        )
                        last_log_time = current_time

            ray.cancel(self.server_task)
            raise TimeoutError("Server failed to start within the timeout period.")

    async def _safe_post_request(self, url, headers, payload) -> HttpRequestResult:
        try:
            if self.receive_abort_request.is_set():
                return HttpRequestResult(error_type=HttpRequestErrorType.REQUEST_ABORTED, url=url, payload=payload)
            req = self.client.build_request(
                "POST",
                url,
                headers=headers,
                json=payload,
            )
            r = await self.client.send(req)
            r.raise_for_status()
            return HttpRequestResult(response=r)
        except Exception as e:
            error_type = HttpRequestErrorType.from_exception(e)
            result = HttpRequestResult(error_type=error_type, exception=e, url=url, payload=payload)
            return result

    async def _postprocess_full_rollout(
        self,
        rollout_state: RolloutState,
        *,
        response: str,
        response_ids: list[int],
        logprobs: list[float],
        routed_experts: Any,
        finish_reason: str,
        status: Status,
        meta: dict,
        routed_experts_start_len: int,
    ) -> RolloutState:
        """Replace the current turn while preserving its already retained
        routes.

        Args:
            rollout_state (RolloutState): Sample being updated.
            response (str): Current turn's text.
            response_ids (list[int]): Current turn's generated tokens.
            logprobs (list[float]): Current turn's token logprobs.
            routed_experts (Any): Current full routes or returned suffix.
            finish_reason (str): Engine terminal reason.
            status (Status): Parsed rollout status.
            meta (dict): Engine prompt/completion token counts.
            routed_experts_start_len (int): Offset requested from the engine.

        Returns:
            RolloutState: Updated sample with complete retained routing history.
        """
        if routed_experts_start_len and not response_ids:
            # A non-partial empty abort restarts from the original prompt.
            for ref in (rollout_state.routed_experts, routed_experts):
                if isinstance(ref, ray.ObjectRef):
                    free_object_refs([ref])
            routed_experts = None
        else:
            routed_experts = await merge_incremental_routed_experts(
                rollout_state.routed_experts,
                routed_experts,
                start_len=routed_experts_start_len,
                total_len=routed_expert_row_count(meta["prompt_tokens"] + meta["completion_tokens"]),
            )
        rollout_state.extra_fields.pop("_r3_retained_num_rows", None)
        if routed_experts is not None:
            rollout_state.extra_fields["_r3_retained_num_rows"] = routed_expert_row_count(
                meta["prompt_tokens"] + len(response_ids)
            )
        rollout_state.response = response
        rollout_state.response_ids = response_ids
        rollout_state.logprobs = logprobs
        rollout_state.routed_experts = routed_experts
        rollout_state.finish_reason = finish_reason
        rollout_state.status = status
        return rollout_state

    async def _safe_handle_response(self, rollout_state: RolloutState, http_response: httpx.Response) -> RolloutState:
        uid = rollout_state.group_id

        sample_params = rollout_state.sample_params
        is_token_out = sample_params.return_token_ids
        routed_experts_start_len = self._get_routed_experts_start_len(rollout_state)
        response = http_response.json()

        if is_token_out:
            response_ids: list[int] = []
            logprobs: list[float] = []
            routed_experts = None
            pending_ref = None
            returned_response = ""
            should_return_routed_experts = self.enable_return_routed_experts and sample_params.return_routed_experts
            try:
                meta_info = response.get("meta_info") or {}
                finish_reason_info = meta_info.get("finish_reason") or {}
                finish_reason = finish_reason_info.get("type")
                if finish_reason is None:
                    if self.receive_abort_request.is_set():
                        rollout_state.finish_reason = "abort"
                        rollout_state.status = Status.ABORTED
                        self.logger.warning(
                            f"finish_reason is missing in response meta_info when waiting for aborted message {uid}, defaulting to 'abort'. Response: {response}"
                        )
                    else:
                        rollout_state.finish_reason = "error"
                        rollout_state.status = Status.FAILED
                        self.logger.warning(
                            f"finish_reason is missing in response meta_info for message {uid}, defaulting to 'error'. Response: {response}"
                        )
                    rollout_state.error_msg = "Missing finish_reason in response meta_info"
                    return rollout_state
                returned_response = response.get("text", "")
                if should_return_routed_experts:
                    if "routed_experts" not in meta_info:
                        raise ValueError("missing routed_experts in meta_info")
                    routed_experts = meta_info["routed_experts"]
                    if routed_experts is not None:
                        routed_experts = await self._decode_routed_experts(routed_experts)

                    # Validate before publishing a training ref. Other backends may already return one.
                    is_ref = isinstance(routed_experts, ray.ObjectRef)
                    pending_ref = routed_experts if is_ref else None
                    # Claim the one-shot key, but validate counts before slicing tokens or publishing a training ref.
                    for field in ("prompt_tokens", "completion_tokens"):
                        count = meta_info.get(field)
                        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                            raise ValueError(f"Expected a non-negative integer for {field}, got {count!r}")

                # 获取response_ids && respoonse_ids
                if (
                    "output_token_logprobs" in response["meta_info"]
                    and response["meta_info"]["output_token_logprobs"] is not None
                ):
                    response_ids = [item[1] for item in response["meta_info"]["output_token_logprobs"]]
                    logprobs = [item[0] for item in response["meta_info"]["output_token_logprobs"]]
                else:
                    num_return_tokens = response["meta_info"].get("completion_tokens", 0)
                    response_ids = response["output_ids"][-num_return_tokens:] if num_return_tokens > 0 else []
                rollout_status = update_status_from_finish_reason(finish_reason)
                if should_return_routed_experts:
                    interrupted = rollout_status == Status.ABORTED or self.receive_abort_request.is_set()
                    if interrupted:
                        if len(response_ids) != meta_info["completion_tokens"]:
                            raise ValueError("Interrupted completion_tokens does not match response_ids")
                        # The merge validates incremental segments before committing history.
                        if response_ids and not routed_experts_start_len and routed_experts is not None:
                            expected = routed_expert_row_count(meta_info["prompt_tokens"] + len(response_ids))
                            routes = await routed_experts if is_ref else routed_experts
                            if len(routes) != expected:
                                raise ValueError(f"Interrupted routed_experts length mismatch: expected={expected}")
                    if rollout_status == Status.ABORTED and response_ids and routed_experts is None:
                        raise ValueError("missing routed_experts")

                # 检查输出结果
                if rollout_status == Status.COMPLETED:
                    validation_errors = []

                    if not response_ids:
                        validation_errors.append("empty response_ids")

                    if not response:
                        validation_errors.append("empty response text")

                    if sample_params.return_logprob and not logprobs:
                        validation_errors.append("missing logprobs")

                    if should_return_routed_experts and routed_experts is None:
                        validation_errors.append("missing routed_experts")

                    if validation_errors:
                        error_msg = f"Incomplete rollout data for msg {uid}: {', '.join(validation_errors)}"
                        self.logger.error(error_msg)
                        rollout_state.status = Status.FAILED
                        rollout_state.error_msg = error_msg
                        return rollout_state
                elif rollout_status == Status.FAILED:
                    error_msg = f"Rollout failed for msg {uid} with finish_reason {finish_reason}"
                    self.logger.error(error_msg)
                    rollout_state.status = Status.FAILED
                    rollout_state.error_msg = error_msg
                    return rollout_state

                if self.enable_partial_rollout:
                    prompt_tokens = meta_info["prompt_tokens"]
                    completion_tokens = meta_info["completion_tokens"]

                # Transfer ownership only after validation. Failed samples retain history for reset_response.
                if routed_experts is not None and pending_ref is None:
                    routed_experts = ray.put(routed_experts)
                pending_ref = None
                if self.enable_partial_rollout:
                    rollout_state = await self.partial_rollout_handler.postprocess(
                        rollout_state,
                        response=returned_response,
                        response_ids=response_ids,
                        logprobs=logprobs,
                        routed_experts=routed_experts,
                        finish_reason=finish_reason,
                        status=rollout_status,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        routed_experts_start_len=routed_experts_start_len,
                    )
                else:
                    rollout_state = await self._postprocess_full_rollout(
                        rollout_state,
                        response=returned_response,
                        response_ids=response_ids,
                        logprobs=logprobs,
                        routed_experts=routed_experts,
                        finish_reason=finish_reason,
                        status=rollout_status,
                        meta=response["meta_info"],
                        routed_experts_start_len=routed_experts_start_len,
                    )
                return rollout_state
            except (ValueError, AssertionError) as e:
                error_msg = f"R3 response rejected for rollout {uid}: {e}"
                self.logger.error(error_msg)
                rollout_state.status = Status.FAILED
                rollout_state.error_msg = error_msg
                return rollout_state
            except KeyError as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"Missing expected key {e} in response {response_for_log} for {uid}"
                raise RuntimeError(error_msg)
            except IndexError as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"Index error {e} while processing response {response_for_log} for {uid}"
                raise RuntimeError(error_msg)
            except json.JSONDecodeError as e:
                error_msg = f"JSONDecodeError: {e} when processing response {response} for {uid}"
                raise RuntimeError(error_msg)
            except TypeError as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"TypeError: {e} when processing response {response_for_log} for {uid}"
                raise RuntimeError(error_msg)
            except Exception as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"Unexpected error: {e} when processing response {response_for_log} for {uid}\nTraceback: {traceback.format_exc()}"
                raise RuntimeError(error_msg)
            finally:
                if pending_ref is not None:
                    free_object_refs([pending_ref])
        else:
            # v1/chat/completions API response
            try:
                returned_response = response["choices"][0]["message"]["content"]
                finish_reason = response["choices"][0]["finish_reason"]
                rollout_status = update_status_from_finish_reason(finish_reason)
                if rollout_status == Status.COMPLETED and not returned_response:
                    self.logger.error(f"Empty response text for msg {uid} with finish_reason {finish_reason}")
                    rollout_state.status = Status.FAILED
                    rollout_state.error_msg = "Empty response text"
                    return rollout_state

                rollout_state.response = returned_response
                rollout_state.finish_reason = finish_reason
                rollout_state.status = rollout_status
                return rollout_state
            except KeyError as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"Missing expected key {e} in response {response_for_log} for {uid}"
                raise RuntimeError(error_msg)
            except IndexError as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"Index error {e} while processing response {response_for_log} for {uid}"
                raise RuntimeError(error_msg)
            except AssertionError as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"AssertionError: {e} when processing response {response_for_log} for {uid}"
                raise RuntimeError(error_msg)
            except json.JSONDecodeError as e:
                error_msg = f"JSONDecodeError: {e} when processing response {response} for {uid}"
                raise RuntimeError(error_msg)
            except TypeError as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"TypeError: {e} when processing response {response_for_log} for {uid}"
                raise RuntimeError(error_msg)
            except Exception as e:
                response_for_log = {k: v for k, v in response.items() if k not in ("logprobs", "response_ids")}
                error_msg = f"Unexpected error: {e} when processing response {response_for_log} for {uid}\nTraceback: {traceback.format_exc()}"
                raise RuntimeError(error_msg)

    def _adapt_input_to_openai_spec(self, prompts, tools, tool_choice):
        openai_prompts = []
        openai_tools = []
        # transform claude spec to openai spec
        # 1. transform system prompt: concat provided system_prompt to input prompt
        system_prompt = self.config.system_prompt
        if system_prompt:
            system_prompt_json = {"role": "system", "content": f"{system_prompt}"}
            prompts.insert(0, system_prompt_json)
        # 2. transform multi-modal usage
        for prompt in prompts:
            content = prompt["content"]
            openai_content = []
            for item in content:
                if item["type"] == "image":
                    if item["source"]["type"] == "base64":
                        openai_url = f"data:{item['source']['media_type']};base64,{item['source']['data']}"
                    if item["source"]["type"] == "url":
                        openai_url = item["source"]["url"]
                    new_prompt = {"type": "image_url", "image_url": {"url": openai_url}}
                    openai_content.append(new_prompt)
                elif item["type"] == "text":
                    openai_content.append(item)
            new_prompt = copy.deepcopy(prompt)
            new_prompt["content"] = openai_content
            openai_prompts.append(new_prompt)
        # 3. transform tool use
        for tool in tools:
            openai_tool = {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            openai_tools.append(openai_tool)
        return openai_prompts, openai_tools

    def _check_infer_engine_version(self, return_token_ids: bool):
        # TODO(@duanyanhui): remove this check when all backends support return_token_ids
        if self.check_flag:
            if os.environ.get("XTUNER_USE_VLLM", "0") == "1":
                if return_token_ids:
                    self.logger.error(
                        "VLLM backend does not support return_token_ids or generate with input_ids as input in Xtuner now"
                    )
            elif os.environ.get("XTUNER_USE_LMDEPLOY", "0") == "1":
                import lmdeploy

                lmdeploy_version = lmdeploy.__version__
                if return_token_ids and Version(lmdeploy_version) < Version("0.10.2"):
                    self.logger.error(
                        f"You should use lmdeploy >= v0.10.2 to support return_token_ids, but current version is {lmdeploy_version}"
                    )
            self.check_flag = False

    @abstractmethod
    def _get_request_payload(self, rollout_state: RolloutState) -> dict:
        """Abstract method to create a generation request.

        Must be implemented by subclasses.
        """
        raise NotImplementedError("_create_request must be implemented in subclass")

    @abstractmethod
    def _transform_rollout_config_to_server_configs(self):
        """Abstract method to transform rollout config to server configs.

        Must be implemented by subclasses.
        """
        raise NotImplementedError("_transform_rollout_config_to_server_configs must be implemented in subclass")

    @abstractmethod
    def _transform_sample_params(self, sample_params: SampleParams) -> dict:
        """Abstract method to transform rollout config to server configs.

        Must be implemented by subclasses.
        """
        raise NotImplementedError("_transform_rollout_config_to_server_configs must be implemented in subclass")

    @abstractmethod
    def offload(self):
        """Abstract method to offload the model and KVcache.

        Must be implemented by subclasses.
        """
        raise NotImplementedError("reset_prefix_cache must be implemented in subclass")

    @abstractmethod
    def onload_weights(self):
        """Abstract method to onload the model weights.

        Must be implemented by subclasses.
        """
        pass

    @abstractmethod
    def onload_kvcache(self):
        """Abstract method to onload the KV cache.

        Must be implemented by subclasses.
        """
        pass
