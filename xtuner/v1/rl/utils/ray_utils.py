import atexit
import os
import signal
import subprocess
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np
import ray
import torch
from ray import ObjectRef

from xtuner.v1.data_proto.rl_data import MM_PIXEL_FIELDS, RolloutState
from xtuner.v1.utils.logger import get_logger

from .misc import find_free_ports


if TYPE_CHECKING:
    from .ray_accelerator_worker import AcceleratorType


logger = get_logger()


@ray.remote
def find_master_addr_and_port(
    nums: int = 1, start_port: Optional[int] = None, end_port: Optional[int] = None
) -> tuple[str, int] | tuple[str, list[int]]:
    """Finds an available master address and a specified number of ports.

    This remote function gets the node's IP address and binds to one or more
    available ports, which can be used for distributed communication.

    Args:
        nums (int): The number of ports to find. Defaults to 1.
        start_port (Optional[int]): The starting port to search from.
            If None, random available ports will be used. Defaults to None.
        end_port (Optional[int]): The ending port to search to (exclusive).
            If start_port is None, this parameter is ignored. Defaults to None.

    Returns:
        A tuple containing the address and a single port if `nums` is 1,
        or a list of ports if `nums` is greater than 1.
    """
    addr = ray.util.get_node_ip_address()
    ports = find_free_ports(nums=nums, host="", start_port=start_port, end_port=end_port)

    if len(ports) == 1:
        return addr, ports[0]
    else:
        return addr, ports


@ray.remote
def get_accelerator_ids(accelerator: str) -> list:
    """Get the IDs of the available accelerators (GPUs, NPUs, etc.) in the Ray
    cluster."""
    return ray.get_runtime_context().get_accelerator_ids()[accelerator]


def get_ray_accelerator() -> "AcceleratorType":
    from xtuner.v1.utils.device import get_device

    """Get the type of accelerator available in the Ray environment.

    This function checks for the availability of CUDA and NPU devices and
    returns the corresponding accelerator type.

    Returns:
        AcceleratorType: The type of accelerator ("GPU" or "NPU").

    Raises:
        NotImplementedError: If neither CUDA nor NPU is available.
    """
    accelerator = None
    if get_device() == "cuda":
        accelerator = "GPU"
        return "GPU"
    else:
        try:
            import torch_npu  # noqa: F401

            accelerator = "NPU"
        except ImportError:
            pass

    if accelerator is None:
        raise NotImplementedError(
            "Supports only CUDA or NPU. If your device is CUDA or NPU, "
            "please make sure that your environmental settings are "
            "configured correctly."
        )

    return cast("AcceleratorType", accelerator)


def free_object_refs(refs: ObjectRef | Iterable[ObjectRef]) -> None:
    if isinstance(refs, ObjectRef):
        refs = [refs]

    seen: set[str] = set()
    valid_refs = []
    for ref in refs:
        if not isinstance(ref, ObjectRef):
            continue
        ref_key = ref.hex()
        if ref_key in seen:
            continue
        seen.add(ref_key)
        valid_refs.append(ref)
    if not valid_refs:
        return

    try:
        ray._private.internal_api.free(valid_refs, local_only=False)
    except Exception:
        ray.internal.free(valid_refs, local_only=False)


def convert_media_payload(value: Any, media_dtype: torch.dtype | None) -> Any:
    """Convert floating-point pixel payloads to contiguous CPU tensors in
    ``media_dtype``."""
    if media_dtype is None:
        return value
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        return value.detach().to(device="cpu", dtype=media_dtype).contiguous()
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
        if not value.flags.writeable or any(stride < 0 for stride in value.strides):
            value = value.copy()
        return torch.from_numpy(value).to(dtype=media_dtype).contiguous()
    return value


def put_to_ray(data: RolloutState, *, media_dtype: torch.dtype | None = torch.bfloat16) -> RolloutState:
    """Move multimodal pixel arrays in ``data.mm_info`` into the Ray object
    store.

    When ``media_dtype`` is set (default ``torch.bfloat16``, matching SFT's
    ``glm53_vl_sft_collator``), floating-point pixel payloads are stored as
    contiguous CPU tensors in ``media_dtype`` before ``ray.put`` to halve Ray
    object store footprint and transfer volume. Non-floating payloads or calls
    with ``media_dtype=None`` are stored unchanged. Fields already holding a
    single ``ObjectRef`` or a list of ``ObjectRef`` values are left untouched.
    """
    if data.mm_info is None:
        return data
    for name in MM_PIXEL_FIELDS:
        value = data.mm_info.get(name, None)
        if value is None or isinstance(value, ray.ObjectRef):
            continue
        if isinstance(value, list) and all(isinstance(item, ray.ObjectRef) for item in value):
            continue
        data.mm_info[name] = ray.put(convert_media_payload(value, media_dtype))
    return data


def close_ray():
    """Clean up the ray resource."""
    # 1. Shutdown ray if initialized
    try:
        if ray.is_initialized():
            ray.shutdown()
            logger.info("Ray shutdown successfully")
    except Exception as e:
        logger.warning(f"Error during ray.shutdown(): {e}")

    # 2. Stop ray launched by CLI
    try:
        result = subprocess.run(["ray", "stop", "--force"], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            logger.warning(f"Ray stop failed: {result.stderr}")
    except Exception as e:
        logger.warning(f"Error stopping ray cluster: {e}")


def register_cleanup():
    """Register cleanup handlers for Ray on exit and signals."""
    _cleaned = False
    owner_pid = os.getpid()

    def cleanup_once():
        nonlocal _cleaned
        if os.getpid() == owner_pid and not _cleaned:
            _cleaned = True
            close_ray()

    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, cleaning up...")
        cleanup_once()
        import sys

        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    atexit.register(cleanup_once)


def bind_train_rollout(
    train_workers,
    rollout_controller,
    rollout_config,
) -> None:
    """Bind the training and rollout workers for updating weights.

    This function retrieves rollout information from the rollout controller
    and distributes it to the training workers, enabling them to update the
    rollout models' weights.

    Args:
        train_workers: A list of training worker actors.
        rollout_controller: The rollout controller actor.
    """
    targets = ray.get(rollout_controller.get_weight_update_targets.remote())  # type: ignore[attr-defined]
    ray.get(
        [
            worker.bind_rollout_weight_update.remote(
                targets=targets,
                rollout_config=rollout_config,
            )
            for worker in train_workers
        ]
    )  # type: ignore[attr-defined]
    return
