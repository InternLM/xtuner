import torch
from torch.optim import Optimizer as TorchOptimizer

from xtuner.v1.utils import get_torch_device_module


class Optimizer(TorchOptimizer):
    """Base optimizer that can move its existing tensor state between
    devices."""

    offload_non_blocking: bool = True

    def keeps_state_on_host(self, param: torch.Tensor) -> bool:
        """Whether ``param``'s state lives on the host by this optimizer's
        residency policy; such state is left where it is."""
        return False

    def put_state_to_device(self, device: torch.device | str) -> bool:
        """Move existing tensor state onto ``device``.

        The state a ``keeps_state_on_host`` parameter keeps on the host stays there.

        Args:
            device (torch.device | str): Target device. An accelerator without an index is the current device.

        Returns:
            bool: Whether any state tensor moved.
        """
        if not self.state:
            return False

        target = torch.device(device)
        # An accelerator device without an index names the current device.
        if target.type != "cpu" and target.index is None:
            target = torch.device(target.type, get_torch_device_module().current_device())

        non_blocking = target.type != "cpu" or self.offload_non_blocking
        moved = False
        for param, state in self.state.items():
            if not isinstance(state, dict) or self.keeps_state_on_host(param):
                continue
            for key, value in list(state.items()):
                # Parameters, gradients, and non-tensor metadata are not optimizer state entries.
                if isinstance(value, torch.Tensor) and value.device != target:
                    state[key] = value.to(target, non_blocking=non_blocking)
                    moved = True
        if moved:
            get_torch_device_module().synchronize()
        return moved
