import os
from typing import Any, Dict, List, Literal, Tuple, TypeVar

import ray
import torch
import torch.distributed as dist
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict, field_validator
from ray.actor import ActorClass, ActorProxy
from ray.util.placement_group import (
    VALID_PLACEMENT_GROUP_STRATEGIES,
    PlacementGroup,
    placement_group,
    placement_group_table,
)
from typing_extensions import Annotated

from .ray_utils import find_master_addr_and_port, get_accelerator_ids


PG_READY_TIMEOUT = os.getenv("XTUNER_PG_READY_TIMEOUT", 30)  # default 30 seconds
AcceleratorType = Literal["GPU", "NPU"]
T = TypeVar("T")


class AcceleratorResourcesConfig(BaseModel):
    """Configuration for accelerator resources in a placement group for XTuner.

    This class defines the fundamental configuration parameters for managing
    accelerator resources in Ray placement groups, including resource allocation
    per worker, memory management, and accelerator type specification. It provides
    a unified interface for controlling distributed training resource allocation
    and hardware utilization.

    Args:
        num_accelerators_per_worker (float): Number of accelerators to allocate for
            each worker in the placement group. Defaults to 1.
        num_cpus_per_worker (float): Number of CPUs to allocate per worker in the
            placement group. Defaults to 8.
        cpu_memory_per_worker (int): Amount of CPU memory (in bytes) to allocate
            for each worker in the placement group.
        num_workers (int): Total number of workers in the placement group.
        accelerator (AcceleratorType): Type of accelerator architecture to use
            (e.g., 'GPU', 'NPU').
        num_accelerators_per_node (int): Number of accelerators available on
            each node. Defaults to 8 for GPU and is adjusted to 16 for NPU.
        pg_pack_strategy (str): Ray placement group strategy. Defaults to
            "PACK".

    **Examples:**

    Example configuration for resources::

        resources = AcceleratorResourcesConfig(
            accelerator="GPU",
            num_accelerators_per_worker=1,
            num_cpus_per_worker=12,
            num_workers=args.num_workers,
            cpu_memory_per_worker=16 * 1024**3,  # 16 GB
        )
    """

    model_config = ConfigDict(extra="forbid")
    accelerator: Annotated[
        AcceleratorType, Parameter(help="Architecture of accelerator to use (e.g., 'GPU', 'NPU').")
    ] = "GPU"
    num_workers: Annotated[int, Parameter(help="Number of accelerators in the placement group.")]
    num_cpus_per_worker: Annotated[float, Parameter(help="Number of CPUs to allocate for the placement group.")] = 12
    cpu_memory_per_worker: Annotated[
        int, Parameter(help="Amount of memory (in bytes) to allocate for the placement group.")
    ] = 16 * 1024**3  # 16 GB
    num_accelerators_per_node: Annotated[int, Parameter(help="Number of accelerators available per node.")] = 8
    num_accelerators_per_worker: Annotated[
        float,
        Parameter(help="Number of accelerators to allocate for each worker in the placement group."),
    ] = 1
    pg_pack_strategy: Annotated[
        str,
        Parameter(help="Placement group packing strategy, options: " + ", ".join(VALID_PLACEMENT_GROUP_STRATEGIES)),
    ] = "PACK"

    @field_validator("pg_pack_strategy")
    @classmethod
    def check_pg_pack_strategy(cls, v):
        if v not in VALID_PLACEMENT_GROUP_STRATEGIES:
            raise ValueError(f"pg_pack_strategy must be one of {VALID_PLACEMENT_GROUP_STRATEGIES}")
        return v

    def model_post_init(self, __context: Any) -> None:
        if self.accelerator == "NPU":
            # NOTE: Ascend 910 has 16 NPUs per node
            self.num_accelerators_per_node = 16

    def validate_available_resources(self) -> None:
        """Validate resources against the current Ray cluster.

        Keep this out of model_post_init so CLI overrides can adjust loaded config objects before resource checks run.
        """
        assert ray.is_initialized(), "Ray must be initialized before creating AcceleratorResourcesConfig."

        available_resources = ray.available_resources()
        available_cpus = available_resources.get("CPU", 0)
        available_memory = available_resources.get("memory", 0)
        if self.accelerator == "GPU":
            available_gpus = available_resources.get("GPU", 0)
            assert self.num_workers <= available_gpus, (
                f"Not enough available GPUS in Ray cluster, {available_gpus} less than {self.num_workers}."
            )
        else:  # NPU
            available_npus = available_resources.get("NPU", 0)
            assert self.num_workers <= available_npus, (
                f"Not enough available NPUS in Ray cluster, {available_npus} less than {self.num_workers}."
            )
        # TODO: manage single controller's cpu resource to replace "10" here
        needed_cpu = self.num_cpus_per_worker * self.num_workers + 10
        assert needed_cpu <= available_cpus, (
            f"Not enough available CPUs in Ray cluster, {available_cpus} less than {needed_cpu}."
        )
        needed_memory = self.cpu_memory_per_worker * self.num_workers + 10 * 1024**3
        assert needed_memory <= available_memory, (
            f"Not enough available memory in Ray cluster, {available_memory} less than {needed_memory}."
        )

    @classmethod
    def from_total(
        cls,
        accelerator: AcceleratorType,
        total_accelerators: float | int,
        total_cpus: float | int,
        total_memory: int,
        num_workers: int,
        pg_pack_strategy: str = "PACK",
    ):
        """Create an AcceleratorResourcesConfig from total accelerator, CPU,
        and memory resources.

        Args:
            accelerator (AcceleratorType): Type of accelerator architecture to use
                (e.g., 'GPU', 'NPU').
            total_accelerators (float | int): Total number of accelerators to allocate
                across all workers.
            total_cpus (float | int): Total number of CPUs to allocate across all workers.
            total_memory (int): Total amount of memory (in bytes) to allocate across all workers.
            num_workers (int): Number of workers in the placement group.

        Returns:
            AcceleratorResourcesConfig: A configuration object with the specified resource allocations.
        """
        return cls(
            accelerator=accelerator,
            num_workers=num_workers,
            num_accelerators_per_worker=total_accelerators / num_workers,
            num_cpus_per_worker=total_cpus / num_workers,
            cpu_memory_per_worker=total_memory / num_workers,
            pg_pack_strategy=pg_pack_strategy,
        )


def ensure_pytorch_kernel_cache_dir() -> None:
    """Create PYTORCH_KERNEL_CACHE_PATH before first CUDA JIT."""
    if kernel_cache := os.getenv("PYTORCH_KERNEL_CACHE_PATH"):
        os.makedirs(kernel_cache, exist_ok=True)


class SingleAcceleratorWorker:
    """A base class for a worker that utilizes a single accelerator and
    initializes a distributed process group."""

    def __init__(
        self,
        config,
        rank: int,
        master_addr: str,
        master_port: int,
        world_size: int,
        accelerator: str = "GPU",
    ):
        """Initialize the SingleAcceleratorWorker.

        Args:
            config: The configuration object for the worker.
            rank (int): The rank of this worker in the distributed world.
            master_addr (str): The address of the master node for distributed
                initialization.
            master_port (int): The port of the master node.
            world_size (int): The total number of workers in the distributed
                world.
            accelerator (str): The type of accelerator being used ('GPU' or
                'NPU'). Defaults to "GPU".
        """
        ensure_pytorch_kernel_cache_dir()
        self.config = config
        self.accelerator = accelerator
        self.setup_distributed(rank, master_addr, master_port, world_size)

    @property
    def device_visible_env_name(self):
        """Get the environment variable name for device visibility based on the
        accelerator type.

        Returns:
            str: The name of the environment variable (e.g.,
                'CUDA_VISIBLE_DEVICES').

        Raises:
            ValueError: If the accelerator type is unsupported.
        """
        if self.accelerator == "GPU":
            return "CUDA_VISIBLE_DEVICES"
        elif self.accelerator == "NPU":
            return "ASCEND_RT_VISIBLE_DEVICES"
        else:
            raise ValueError(f"Unsupported accelerator type: {self.accelerator}")

    def get_logical_local_rank(self) -> int:
        """Resolve the assigned accelerator id to the logical local rank.

        Ray reports accelerator ids in the physical numbering space. Torch selects devices from the current visible-
        device list, which is indexed logically from zero after applying visibility masks.
        """
        accelerator_id = str(ray.get_runtime_context().get_accelerator_ids()[self.accelerator][0])
        visible_devices = os.environ.get(self.device_visible_env_name)
        if visible_devices is None:
            return int(accelerator_id)

        visible_device_ids = [device_id.strip() for device_id in visible_devices.split(",") if device_id.strip()]
        if accelerator_id not in visible_device_ids:
            raise ValueError(
                f"Assigned accelerator id {accelerator_id} is not present in "
                f"{self.device_visible_env_name}={visible_devices}."
            )
        return visible_device_ids.index(accelerator_id)

    def setup_distributed(self, rank: int, master_addr: str, master_port: int, world_size: int):
        """Set up the distributed environment for the worker.

        This method configures the necessary environment variables and
        initializes the `torch.distributed` process group.

        Args:
            rank (int): The rank of this worker.
            master_addr (str): The address of the master node.
            master_port (int): The port of the master node.
            world_size (int): The total number of workers.

        Raises:
            ValueError: If the accelerator architecture is unsupported.
        """
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(self.get_logical_local_rank())

        # backend 参数是指定通信后端，不是从环境变量获取
        # - 'nccl': NVIDIA GPU 间通信（推荐用于 GPU）
        # - 'gloo': CPU 通信或跨平台
        # - 'mpi': 需要 MPI 环境
        if self.accelerator == "GPU":
            backend = "nccl"
        elif self.accelerator == "NPU":
            backend = "hccl"
        else:
            raise ValueError(f"Unsupported accelerator architecture: {self.accelerator}")
        # 使用环境变量初始化
        dist.init_process_group(
            backend=backend,
            init_method="env://",  # 这告诉 PyTorch 从环境变量读取配置
        )

    def test_all_reduce(self):
        """Perform a test all-reduce operation to verify distributed setup.

        Returns:
            torch.Tensor: The tensor after the all-reduce operation.
        """
        tensor = torch.tensor([1.0], device=torch.accelerator.current_accelerator())
        dist.all_reduce(tensor)
        return tensor


class AutoAcceleratorWorkers:
    """A utility class for automatically creating and managing distributed
    workers on accelerators within a Ray PlacementGroup."""

    @staticmethod
    def build_placement_group(resources_config: AcceleratorResourcesConfig, name="train"):
        """Build a Ray PlacementGroup based on the provided resource
        configuration.

        Args:
            resources_config (AcceleratorResourcesConfig): The configuration
                specifying the resources for each worker bundle.

        Returns:
            PlacementGroup: The created Ray PlacementGroup.
        """
        resources_config.validate_available_resources()
        bundles = [
            {
                "CPU": resources_config.num_cpus_per_worker,
                "memory": resources_config.cpu_memory_per_worker,
                resources_config.accelerator: resources_config.num_accelerators_per_worker,
            }
        ] * resources_config.num_workers

        pg_info = ray.util.placement_group_table()
        names = [i["name"] for i in pg_info.values() if i.get("state") not in ["REMOVED", "REMOVING"]]

        if name in names:
            pg = ray.util.get_placement_group(name)
        else:
            pg = placement_group(bundles=bundles, strategy=resources_config.pg_pack_strategy, name=name)
            ray.get(pg.ready(), timeout=PG_READY_TIMEOUT)
        return pg

    @staticmethod
    def get_device_type(pg: PlacementGroup) -> AcceleratorType:
        """Determine the type of accelerator used in a PlacementGroup.

        Args:
            pg (PlacementGroup): The placement group to inspect.

        Returns:
            AcceleratorType: The type of accelerator ('GPU' or 'NPU').

        Raises:
            ValueError: If mixed accelerator types are detected or no
                accelerators are found.
        """
        bundles = pg.bundle_specs
        if all("GPU" in bundle for bundle in bundles):
            return "GPU"
        elif all("NPU" in bundle for bundle in bundles):
            return "NPU"
        elif any("GPU" in bundle for bundle in bundles) or any("NPU" in bundle for bundle in bundles):
            raise ValueError("Mixed accelerator types detected in the placement group.")
        else:
            raise ValueError("No accelerators found in the placement group.")

    @staticmethod
    def get_pg_options(pg: PlacementGroup) -> Dict:
        """Provide a dictionary of resource requests for Ray tasks or actors
        that need to be scheduled on a node with a specific accelerator.

        By requesting a fractional amount (e.g., 0.01) of a CPU and an accelerator,
        it ensures the task is co-located with the target hardware without
        blocking the main workload from acquiring the full accelerator.

        Args:
            pg (PlacementGroup): The placement group to get options for.

        Returns:
            Dict: A dictionary of Ray resource options for `task.options()`.

        Raises:
            ValueError: If the accelerator architecture is unsupported.
        """
        accelerator = AutoAcceleratorWorkers.get_device_type(pg)

        if accelerator == "GPU":
            return {"num_cpus": 0.01, "num_gpus": 0.01}
        elif accelerator == "NPU":
            return {"num_cpus": 0.01, "resources": {"NPU": 0.01}}
        else:
            raise ValueError(f"Unsupported accelerator architecture: {accelerator}")

    @staticmethod
    def get_spmd_info(pg: PlacementGroup) -> Tuple[List[int], str, int, int]:
        """Get SPMD (Single Program, Multiple Data) info from the placement
        group.

        This includes the sorted bundle indices, master address, master port,
        and world size, which are essential for initializing a distributed
        process group.

        Args:
            pg (PlacementGroup): The placement group.

        Returns:
            Tuple[List[int], str, int, int]: A tuple containing:
                - sorted_bundle_idxs (List[int]): The bundle indices sorted by
                  node and local rank.
                - master_addr (str): The address of the master worker (rank 0).
                - master_port (int): The port for distributed communication.
                - world_size (int): The total number of workers.

        Raises:
            RuntimeError: If Ray is not initialized.
            AssertionError: If a bundle does not have exactly one accelerator.
        """
        if not ray.is_initialized():
            raise RuntimeError("Ray is not initialized. Please initialize Ray before calling this method.")
        accelerator = AutoAcceleratorWorkers.get_device_type(pg)
        pg_options = AutoAcceleratorWorkers.get_pg_options(pg)
        pg_info = placement_group_table(pg)
        bundles_to_node = pg_info.get("bundles_to_node_id", {})

        node_accelerator_infos: Dict[str, Dict[int, int]] = {}

        for bundle_idx, node_id in bundles_to_node.items():
            accelerator_ids_ref = get_accelerator_ids.options(
                placement_group=pg, placement_group_bundle_index=int(bundle_idx), **pg_options
            ).remote(accelerator)

            accelerator_ids = ray.get(accelerator_ids_ref)
            assert len(accelerator_ids) == 1, "Expected exactly one accelerator ID per bundle."

            local_rank = int(accelerator_ids[0])

            if node_id not in node_accelerator_infos:
                node_accelerator_infos[node_id] = {}
            node_accelerator_infos[node_id][local_rank] = bundle_idx

        sorted_bundle_idxs = []
        for node_id, infos in node_accelerator_infos.items():
            for rank in sorted(infos.keys()):
                bundle_idx = infos[rank]
                sorted_bundle_idxs.append(bundle_idx)

        master_addr, master_port = ray.get(
            find_master_addr_and_port.options(
                placement_group=pg, placement_group_bundle_index=sorted_bundle_idxs[0], **pg_options
            ).remote()
        )

        world_size = len(sorted_bundle_idxs)

        return sorted_bundle_idxs, master_addr, master_port, world_size

    @classmethod
    def from_config(cls, worker_cls, worker_config, accelerator_config: AcceleratorResourcesConfig):
        """Create workers and a placement group from configuration objects.

        Args:
            worker_cls: The class of the worker to instantiate.
            worker_config: The configuration for each worker instance.
            accelerator_config (AcceleratorResourcesConfig): The configuration
                for the accelerator resources.

        Returns:
            Tuple[List[T], List[Tuple[int, int]], PlacementGroup]: A tuple containing a list
                of worker instances, a list of their corresponding
                (rank, bundle_index) and placement group.
        """
        pg = AutoAcceleratorWorkers.build_placement_group(accelerator_config)
        workers_list, rank_bundle_idx_list = cls.from_placement_group(worker_cls, worker_config, pg)

        return workers_list, rank_bundle_idx_list, pg

    @classmethod
    def from_placement_group(
        cls, worker_cls: ActorClass[T], worker_config, pg: PlacementGroup
    ) -> tuple[list[ActorProxy[T]], list[tuple[int, int]]]:
        """Create workers from an existing placement group.

        Compiler cache defaults are isolated by placement group ID and rank.
        Actor runtime_env overrides process settings; explicit compiler paths and
        XTUNER_COMPILE_CACHE_DIR retain their existing import-time semantics.

        Args:
            worker_cls: The class of the worker to instantiate.
            worker_config: The configuration for each worker instance.
            pg (PlacementGroup): The existing placement group to use.

        Returns:
            Tuple[List[T], List[Tuple[int, int]]]: A tuple containing a list
                of worker instances and a list of their corresponding
                (rank, bundle_index).
        """
        pg_options = cls.get_pg_options(pg)
        device_type = cls.get_device_type(pg)
        sorted_bundle_idxs, master_addr, master_port, world_size = cls.get_spmd_info(pg)

        base_runtime_env = worker_cls._default_options.get("runtime_env") or {}
        cache_root = os.getenv("XTUNER_PER_RANK_CACHE_ROOT") or "/tmp"
        workers_list: list[ActorProxy[T]] = []
        rank_bundle_idx_list: list[tuple[int, int]] = []
        for rank, bundle_idx in enumerate(sorted_bundle_idxs):
            rank_cache = os.path.join(cache_root, f"cache_pg_{pg.id.hex()}", f"rank_{rank}")
            env_vars = dict(base_runtime_env.get("env_vars") or {})
            if "XTUNER_COMPILE_CACHE_DIR" in os.environ:
                env_vars.setdefault("XTUNER_COMPILE_CACHE_DIR", os.environ["XTUNER_COMPILE_CACHE_DIR"])
            for name, directory in (
                ("TRITON_CACHE_DIR", "triton"),
                ("TILELANG_CACHE_DIR", "tilelang"),
                ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                ("PYTORCH_KERNEL_CACHE_PATH", "torch_kernels"),
            ):
                if name in os.environ:
                    env_vars.setdefault(name, os.environ[name])
                # 已有共享根时由 xtuner.v1 派生编译器路径；kernel cache 不在其派生项内。
                elif not env_vars.get("XTUNER_COMPILE_CACHE_DIR") or name == "PYTORCH_KERNEL_CACHE_PATH":
                    env_vars.setdefault(name, os.path.join(rank_cache, directory))
            worker = worker_cls.options(
                placement_group=pg,
                placement_group_bundle_index=bundle_idx,
                runtime_env={**base_runtime_env, "env_vars": env_vars},
                **pg_options,
            ).remote(worker_config, rank, master_addr, master_port, world_size, device_type)
            workers_list.append(worker)
            rank_bundle_idx_list.append((rank, bundle_idx))

        return workers_list, rank_bundle_idx_list
