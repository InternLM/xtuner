"""Model CPU destinations: run GPU cases with torchrun --nproc_per_node=2."""

import importlib
import io
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.testing._internal.distributed.fake_pg import FakeStore

from xtuner.v1.config import FSDPConfig
from xtuner.v1.float8.float8_linear_tile_wise import TileWiseFloat8Linear
from xtuner.v1.float8.fsdp_utils import WeightWithDynamicTilewiseFloat8CastTensor
from xtuner.v1.model.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.utils.model_offload import offload_to_pinned_cpu
from xtuner.v1.utils.pinned_memory import allocate_pinned_like


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class TinyModel(BaseModel):
    def __init__(self, device: str = "cpu") -> None:
        super().__init__(XTunerBaseModelConfig())
        self.first = nn.Linear(7, 5, device=device)
        self.last = nn.Linear(5, 1, device=device, bias=False)
        self.register_buffer("counter", torch.tensor(3, dtype=torch.int64, device=device))
        self._init_load_spec()

    def to_hf_key_list(self, key: str) -> list[str]:
        return [key]

    _model_hf_keys = to_hf_key_list

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.last(self.first(inputs))


class PrecisionModel(TinyModel):
    def __init__(self, device: str = "cpu") -> None:
        super().__init__(device)
        self.register_parameter("scale", nn.Parameter(torch.tensor([1.125, 2.25], device=device)))
        self.register_buffer("running_stat", torch.tensor([3.5, 4.75], device=device))
        self.fp32_param_names = ("scale",)
        self.fp32_buffer_names = ("running_stat",)
        self._init_load_spec()


def _check_precision_checkpoint(model: PrecisionModel, path: Path) -> None:
    identities = {name: id(param) for name, param in model.named_parameters()}
    snapshot = {name: _local(value).detach().cpu().clone() for name, value in model.state_dict().items()}
    for name in ("scale", "running_stat"):
        assert snapshot[name].dtype == torch.float32
        assert (
            model.precision.save_dtype(name, snapshot[name].dtype, is_buffer=name == "running_stat") == torch.float32
        )
    assert model.precision.save_dtype("first.weight", model.first.weight.dtype, is_buffer=False) == torch.bfloat16
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)
    with torch.no_grad():
        for tensor in model.state_dict().values():
            _local(tensor).zero_()
    model.load_state_dict(restored)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(_local(value), snapshot[name])
    dcp.save({"model": model.state_dict()}, checkpoint_id=path)
    with torch.no_grad():
        for tensor in model.state_dict().values():
            _local(tensor).zero_()
    dcp.load({"model": model.state_dict()}, checkpoint_id=path)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(_local(value), snapshot[name])
    assert {name: id(param) for name, param in model.named_parameters()} == identities


class TestModelOffloadCPU:
    def test_precision_policy_offset_parameter_buffer_and_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # CPU exercises real policy/checkpoint code; accelerator synchronization alone is mocked.
        base_module = importlib.import_module("xtuner.v1.model.base")
        monkeypatch.setattr(base_module.DEVICE_MODULE, "synchronize", lambda: None)
        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
        try:
            model = PrecisionModel()
            model._to_device_dtype(dtype=torch.bfloat16)
            assert model.running_stat.dtype == torch.float32
            assert model.first.weight.dtype == torch.bfloat16
            mesh = init_device_mesh("cpu", (1,))
            slab = torch.tensor([0.0, 1.125, 2.25, 3.5, 4.75])
            local = slab[1:3]
            spec = DTensorSpec(mesh, (Replicate(),), tensor_meta=TensorMeta(local.shape, local.stride(), local.dtype))
            model.scale = nn.Parameter(DTensor(local, spec, requires_grad=True))
            model.running_stat = slab[3:5]
            model.scale.grad = torch.ones_like(model.scale)
            gradient = model.scale.grad
            for step in range(2):
                model.to_device("cpu")
                assert model.scale.grad is gradient and gradient.dtype == torch.float32
                _check_precision_checkpoint(model, tmp_path / f"precision-{step}")
                assert model.scale.storage_offset() == 1
                assert model.running_stat.storage_offset() == 3
        finally:
            dist.destroy_process_group()

    def test_cpu_noop_keeps_parameters_gradients_and_buffers(self) -> None:
        model = TinyModel()
        parameter = model.first.weight
        gradient = torch.ones_like(parameter)
        parameter.grad = gradient
        buffer = model.counter
        offload_to_pinned_cpu(model)
        assert model.first.weight is parameter
        assert parameter.grad is gradient
        assert model.counter is buffer

    def test_checkpoint_boundary_preserves_hooks_destination_and_live_parameters(self) -> None:
        dist.init_process_group("fake", rank=0, world_size=2, store=FakeStore())
        try:
            model = TinyModel()
            mesh = init_device_mesh("cpu", (2,))
            slab = torch.arange(40.0)
            local = slab[2:37].view(5, 7)
            spec = DTensorSpec(mesh, (Replicate(),), tensor_meta=TensorMeta(local.shape, local.stride(), local.dtype))
            parameter = nn.Parameter(DTensor(local, spec, requires_grad=False))
            model.first.weight = parameter
            calls: list[tuple[str, str, bool]] = []

            def before(module: nn.Module, prefix: str, keep_vars: bool) -> None:
                calls.append(("pre", prefix, keep_vars))

            def after(module: nn.Module, state: dict[str, Any], prefix: str, metadata: dict[str, Any]) -> None:
                calls.append(("post", prefix, False))
                # A hook may create a fresh offset wrapper after the ordinary detach.
                state[prefix + "hook"] = parameter.detach()

            model.register_state_dict_pre_hook(before)
            model.register_state_dict_post_hook(after)
            untouched = parameter.detach()
            destination = OrderedDict({"actor.foreign": untouched, "other.weight": untouched})
            state = model.state_dict(destination=destination, prefix="actor.")
            assert state is destination
            assert state["actor.foreign"] is untouched and state["other.weight"] is untouched
            assert calls == [("pre", "actor.", False), ("post", "actor.", False)]
            for key in ("actor.first.weight", "actor.hook"):
                assert state[key].storage_offset() == 0
                assert state[key]._spec is parameter._spec
                assert state[key]._local_tensor.untyped_storage() is local.untyped_storage()
            assert model.first.weight is parameter and parameter.storage_offset() == 2
            state = model.state_dict()
            stream = io.BytesIO()
            torch.save(state, stream)
            stream.seek(0)
            restored = torch.load(stream, weights_only=False)
            torch.testing.assert_close(restored["first.weight"].to_local(), local)
            assert state._metadata["first"]["version"] == model.first._version
            assert model.state_dict(keep_vars=True)["first.weight"] is parameter
            with pytest.warns(FutureWarning):
                positional = model.state_dict(None, "legacy.", False)
            assert positional["legacy.first.weight"].storage_offset() == 0
            with pytest.warns(FutureWarning):
                live = model.state_dict(None, "legacy.", True)
            assert live["legacy.first.weight"] is parameter
        finally:
            dist.destroy_process_group()

    def test_differentiable_buffer_keeps_autograd(self) -> None:
        model = nn.Module()
        model.register_buffer("value", torch.ones(2, requires_grad=True))
        offload_to_pinned_cpu(model)
        model.value.sum().backward()
        torch.testing.assert_close(model.value.grad, torch.ones(2))


class TestTilewiseModelOffloadCPU:
    """Tilewise FP8 wrapper offload pooling exercised without a CUDA driver."""

    @pytest.fixture
    def model_offload(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        module = importlib.import_module("xtuner.v1.utils.model_offload")
        monkeypatch.setattr(module, "_is_cuda_tensor", lambda tensor: tensor.device.type in ("cpu", "cuda"))
        original_empty = torch.empty

        def empty(*args: Any, **kwargs: Any) -> torch.Tensor:
            kwargs.pop("pin_memory", None)
            return original_empty(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", empty)
        return module

    def test_tilewise_wrapper_weights_pool_masters_and_preserve_metadata(self, model_offload: Any) -> None:
        # 参数和非可微 buffer 共享主权重存储；与原生设备迁移一致，只保留量化类型和原始形状。
        model = nn.Module()
        values = [torch.arange(32.0).reshape(4, 8), torch.arange(32.0, 64.0).reshape(4, 8)]
        for index, value in enumerate(values):
            weight = nn.Parameter(WeightWithDynamicTilewiseFloat8CastTensor(value, torch.float8_e4m3fn, (2, 16)))
            weight._precomputed_scale = torch.ones(1, 2)
            model.register_parameter(f"w{index}", weight)
        scale = torch.full((1, 2), 2.0)
        precomputed_w = torch.ones(3, 4, dtype=torch.float8_e4m3fn)
        model.register_buffer(
            "b",
            WeightWithDynamicTilewiseFloat8CastTensor(
                torch.ones(4, 8), torch.float8_e4m3fn, (2, 16), scale, precomputed_w
            ),
        )
        identities = {name: id(param) for name, param in model.named_parameters()}
        model_offload.offload_to_pinned_cpu(model)
        assert {name: id(param) for name, param in model.named_parameters()} == identities
        weights = [model.w0, model.w1]
        assert all(type(weight) is WeightWithDynamicTilewiseFloat8CastTensor for weight in weights)
        assert all(weight._dtype == torch.float8_e4m3fn and weight._ori_shape == (2, 16) for weight in weights)
        for weight, value in zip(weights, values, strict=True):
            torch.testing.assert_close(weight._tensor, value)
        assert weights[0]._tensor.untyped_storage().data_ptr() == weights[1]._tensor.untyped_storage().data_ptr()
        assert type(model.b) is WeightWithDynamicTilewiseFloat8CastTensor
        assert model.b._dtype == torch.float8_e4m3fn and model.b._ori_shape == (2, 16)
        for wrapper in (*weights, model.b):
            assert wrapper._precomputed_scale is None and wrapper._precomputed_w is None
        torch.testing.assert_close(model.b._tensor, torch.ones(4, 8))
        assert model.b._tensor.untyped_storage().data_ptr() == weights[0]._tensor.untyped_storage().data_ptr()

    def test_fsdp_tilewise_weights_pool_padded_backing_views(self, model_offload: Any) -> None:
        # FSDP 均分分片按 padded backing 分配，重包后的本地分片与 backing 共享 slab 存储并保留 spec。
        dist.init_process_group("fake", rank=0, world_size=2, store=FakeStore())
        try:
            mesh = init_device_mesh("cpu", (2,))
            model = nn.Module()
            model.a = TileWiseFloat8Linear(128, 128, bias=False)
            model.b = TileWiseFloat8Linear(128, 128, bias=False)
            fully_shard(model, mesh=mesh)
            group = model._get_fsdp_state()._fsdp_param_group
            assert group is not None
            originals = [param.sharded_param._local_tensor._tensor.detach().clone() for param in group.fsdp_params]
            specs = [param.sharded_param._spec for param in group.fsdp_params]
            identities = {name: id(param) for name, param in model.named_parameters()}
            model_offload.offload_to_pinned_cpu(model)
            assert {name: id(param) for name, param in model.named_parameters()} == identities
            local_masters = []
            for param, original, spec in zip(group.fsdp_params, originals, specs, strict=True):
                local = param.sharded_param._local_tensor
                assert type(local) is WeightWithDynamicTilewiseFloat8CastTensor
                assert local._dtype == torch.float8_e4m3fn and local._ori_shape == (128, 128)
                assert param.sharded_param._spec is spec
                torch.testing.assert_close(local._tensor, original)
                backing = param._sharded_param_data
                assert type(backing) is WeightWithDynamicTilewiseFloat8CastTensor
                assert backing._tensor.numel() == param.padded_sharded_param_size.numel()
                assert backing._tensor.untyped_storage().data_ptr() == local._tensor.untyped_storage().data_ptr()
                local_masters.append(local._tensor)
            assert len({tensor.untyped_storage().data_ptr() for tensor in local_masters}) == 1
        finally:
            dist.destroy_process_group()

    @pytest.mark.parametrize("rows", [129, 1])
    def test_fsdp_uneven_tilewise_shard_falls_back_without_pooling(
        self, model_offload: Any, monkeypatch: pytest.MonkeyPatch, rows: int
    ) -> None:
        # 不均分和空分片都会触发 FSDP 重新填充，回退到原始迁移路径。
        allocated: list[int] = []
        original_allocate = model_offload.allocate_pinned_like

        def allocate(tensors: list[torch.Tensor], **kwargs: Any) -> list[torch.Tensor]:
            allocated.extend(tensor.numel() for tensor in tensors)
            return original_allocate(tensors, **kwargs)

        monkeypatch.setattr(model_offload, "allocate_pinned_like", allocate)
        dist.init_process_group("fake", rank=1, world_size=2, store=FakeStore())
        try:
            mesh = init_device_mesh("cpu", (2,))
            model = nn.Module()
            model.even = TileWiseFloat8Linear(128, 128, bias=False)
            model.uneven = TileWiseFloat8Linear(128, rows, bias=False)
            fully_shard(model, mesh=mesh)
            group = model._get_fsdp_state()._fsdp_param_group
            assert group is not None
            uneven = next(
                param
                for param in group.fsdp_params
                if param.sharded_param._local_tensor.shape != param.padded_sharded_param_size
            )
            even = next(param for param in group.fsdp_params if param is not uneven)
            even_numel = even.sharded_param._local_tensor.numel()
            uneven_local = uneven.sharded_param._local_tensor
            uneven_shape = uneven_local.shape
            uneven_values = uneven_local._tensor.detach().clone()
            uneven_spec = uneven.sharded_param._spec
            uneven_identity = id(uneven.sharded_param)
            model_offload.offload_to_pinned_cpu(model)
            assert allocated == [even_numel]
            assert id(uneven.sharded_param) == uneven_identity
            local = uneven.sharded_param._local_tensor
            assert type(local) is WeightWithDynamicTilewiseFloat8CastTensor
            assert local.shape == uneven_shape
            assert local._dtype == torch.float8_e4m3fn and local._ori_shape == (rows, 128)
            assert uneven.sharded_param._spec is uneven_spec
            torch.testing.assert_close(local._tensor, uneven_values)
            assert uneven._sharded_param_data._tensor.numel() == uneven.padded_sharded_param_size.numel()
            assert (
                uneven._sharded_param_data._tensor.untyped_storage().data_ptr()
                == local._tensor.untyped_storage().data_ptr()
            )
            assert (
                even.sharded_param._local_tensor._tensor.untyped_storage().data_ptr()
                != local._tensor.untyped_storage().data_ptr()
            )
        finally:
            dist.destroy_process_group()

    def test_unknown_tilewise_subclass_falls_back(self, model_offload: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        # 未支持的 wrapper 子类不走池化路径，保持原始表示与存储。
        class UnknownTilewise(WeightWithDynamicTilewiseFloat8CastTensor):
            @classmethod
            def __torch_dispatch__(cls, func: Any, types: Any, args: Any, kwargs: Any = None) -> Any:
                if func == torch.ops.aten.detach.default:
                    return UnknownTilewise(args[0]._tensor, args[0]._dtype, args[0]._ori_shape)
                return super().__torch_dispatch__(func, types, args, kwargs)

        sources: list[torch.Tensor] = []
        original_allocate = model_offload.allocate_pinned_like

        def allocate(tensors: list[torch.Tensor], **kwargs: Any) -> list[torch.Tensor]:
            sources.extend(tensors)
            return original_allocate(tensors, **kwargs)

        monkeypatch.setattr(model_offload, "allocate_pinned_like", allocate)
        model = nn.Module()
        known_base = torch.arange(32.0).reshape(4, 8)
        model.register_parameter(
            "known", nn.Parameter(WeightWithDynamicTilewiseFloat8CastTensor(known_base, torch.float8_e4m3fn, (4, 8)))
        )
        unknown_base = torch.arange(32.0, 64.0).reshape(4, 8)
        model.register_parameter("unknown", nn.Parameter(UnknownTilewise(unknown_base, torch.float8_e4m3fn, (4, 8))))
        model_offload.offload_to_pinned_cpu(model)
        assert len(sources) == 1 and torch.equal(sources[0], known_base)
        assert type(model.known) is WeightWithDynamicTilewiseFloat8CastTensor
        torch.testing.assert_close(model.known._tensor, known_base)
        assert type(model.unknown) is UnknownTilewise
        assert model.unknown._tensor is unknown_base


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestModelOffloadGPU:
    def test_precision_policy_fsdp_offload_checkpoint_roundtrip(self, tmp_path: Path) -> None:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        backend = "cpu:gloo,cuda:nccl"
        if "RANK" in os.environ:
            dist.init_process_group(backend)
        else:
            dist.init_process_group(backend, init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
        try:
            shared_paths = [str(tmp_path)]
            dist.broadcast_object_list(shared_paths, src=0)
            shared_path = Path(shared_paths[0])
            torch.manual_seed(42)
            model = PrecisionModel("cuda")
            model.fully_shard(FSDPConfig(param_dtype=torch.bfloat16, torch_compile=False))
            assert isinstance(model.scale, DTensor)
            assert all(isinstance(placement, Replicate) for placement in model.scale.placements)
            model.scale.grad = torch.ones_like(model.scale)
            original = {name: _local(value).detach().cpu().clone() for name, value in model.state_dict().items()}
            origin = shared_path / "origin"
            origin.mkdir(exist_ok=True)
            model._hf_path = origin
            for step in range(2):
                model.to_device("cpu")
                assert _local(model.scale).is_pinned() and model.running_stat.is_pinned()
                assert _local(model.scale.grad).is_pinned() and model.scale.grad.dtype == torch.float32
                _check_precision_checkpoint(model, shared_path / f"precision-{step}")
                hf_dir = shared_path / f"hf-{step}"
                model.save_hf(hf_dir)
                if dist.get_rank() == 0:
                    exported: dict[str, torch.Tensor] = {}
                    for filename in hf_dir.glob("*.safetensors"):
                        exported.update(load_file(filename))
                    for name in ("scale", "running_stat"):
                        torch.testing.assert_close(exported[name], original[name])
                    assert exported["first.weight"].dtype == torch.bfloat16
                dist.barrier()
                model.to_device("cuda")
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(_local(value).cpu(), original[name])
                assert model.scale.dtype == model.running_stat.dtype == torch.float32
        finally:
            dist.destroy_process_group()

    def test_dense_alias_gradient_and_noncontiguous_roundtrip(self) -> None:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        model = TinyModel("cuda")
        model.register_parameter("transposed", nn.Parameter(torch.arange(15.0, device="cuda").reshape(3, 5).t()))
        model.register_parameter("tied", model.first.weight)
        model.first.weight.grad = torch.full_like(model.first.weight, 2)
        original = {name: param.detach().cpu().clone() for name, param in model.named_parameters()}
        identities = {name: id(param) for name, param in model.named_parameters()}
        for _ in range(3):
            model.to_device("cpu")
            assert model.first.weight is model.tied
            assert {name: id(param) for name, param in model.named_parameters()} == identities
            for name, param in model.named_parameters():
                assert param.is_pinned()
                torch.testing.assert_close(param, original[name])
            assert model.transposed.stride() == (1, 5)
            assert model.first.weight.grad.is_pinned()
            torch.testing.assert_close(model.first.weight.grad, torch.full_like(model.first.weight, 2))
            assert model.counter.dtype == torch.int64 and model.counter.item() == 3
            model.to_device("cuda")
        model(torch.ones(2, 7, device="cuda")).sum().backward()

    def test_nondefault_stream_copy_lifetime(self) -> None:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        stream = torch.cuda.Stream()
        shapes = [torch.empty(262145, device="meta") for _ in range(4)]
        for _ in range(3):
            with torch.cuda.stream(stream):
                model = nn.Module()
                for index in range(4):
                    model.register_parameter(f"p{index}", nn.Parameter(torch.ones(262145, device="cuda")))
                torch.cuda._sleep(5_000_000)
                offload_to_pinned_cpu(model)
                del model
            # Freed views must retain their host allocator events until D2H finishes.
            pressure = allocate_pinned_like(shapes)
            for tensor in pressure:
                tensor.fill_(-7)
            stream.synchronize()
            assert all(torch.all(tensor == -7) for tensor in pressure)
            del pressure
            with torch.cuda.stream(stream):
                model = nn.Module()
                for index in range(4):
                    model.register_parameter(f"p{index}", nn.Parameter(torch.ones(262145, device="cuda")))
                offload_to_pinned_cpu(model)
            stream.synchronize()
            with torch.cuda.stream(stream):
                torch.cuda._sleep(5_000_000)
                model.to("cuda", non_blocking=True)
                outputs = [param.detach() for param in model.parameters()]
                del model
            # Likewise, CPU slabs must not be reused while H2D still reads them.
            pressure = allocate_pinned_like(shapes)
            for tensor in pressure:
                tensor.fill_(-9)
            stream.synchronize()
            assert all(torch.all(tensor == 1).item() for tensor in outputs)

    def test_sparse_and_differentiable_buffers(self) -> None:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        model = TinyModel("cuda")
        source = torch.ones(3, device="cuda", requires_grad=True)
        model.register_buffer("differentiable", source)
        model.register_buffer("sparse", torch.eye(3, device="cuda").to_sparse())
        model.to_device("cpu")
        assert model.sparse.layout == torch.sparse_coo
        torch.testing.assert_close(model.sparse.to_dense(), torch.eye(3))
        model.differentiable.sum().backward()
        torch.testing.assert_close(source.grad, torch.ones(3, device="cuda"))

    @pytest.mark.parametrize("initial_device", ["meta", "cuda"])
    def test_hf_load_refreshes_parent_owned_shards_before_first_forward(
        self, tmp_path: Path, initial_device: str
    ) -> None:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        if "RANK" in os.environ:
            dist.init_process_group("nccl")
        else:
            dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
        try:
            torch.manual_seed(42)
            reference = TinyModel("cuda")
            save_file(
                {name: value.cpu() for name, value in reference.state_dict().items()}, tmp_path / "model.safetensors"
            )
            model = TinyModel(initial_device)
            mesh = init_device_mesh("cuda", (dist.get_world_size(),))
            # The parent owns ordinary leaf parameters. Leaf-only materialization does not
            # run that parent's FSDP _apply reset, exactly as in recursive HF loading.
            fully_shard(model, mesh=mesh)
            if initial_device == "cuda":
                model.first.to_empty(device="cuda", recurse=False)
                model.last.to_empty(device="cuda", recurse=False)
            assert model.from_hf(tmp_path) == (set(reference.state_dict()), set(), set())
            group = model._get_fsdp_state()._fsdp_param_group
            assert group is not None
            assert all(param.sharded_param._local_tensor.device.type == "cuda" for param in group.fsdp_params)
            if initial_device == "meta":
                assert all(param._sharded_param_data.is_meta for param in group.fsdp_params)
            identities = {name: id(param) for name, param in model.named_parameters()}
            snapshot = {name: _local(param).detach().cpu().clone() for name, param in model.named_parameters()}
            for _ in range(3):
                model.to_device("cpu")
                assert {name: id(param) for name, param in model.named_parameters()} == identities
                for name, param in model.named_parameters():
                    torch.testing.assert_close(_local(param), snapshot[name])
                for param in group.fsdp_params:
                    backing = param._sharded_param_data
                    assert backing.is_pinned() and backing.numel() == param.padded_sharded_param_size.numel()
                    assert backing.untyped_storage() is param.sharded_param._local_tensor.untyped_storage()
                stream = io.BytesIO()
                torch.save(model.state_dict(), stream)
                stream.seek(0)
                restored = torch.load(stream, weights_only=False)
                for name in snapshot:
                    torch.testing.assert_close(_local(restored[name]), snapshot[name])
                model.to_device("cuda")
            inputs = torch.ones(2, 7, device="cuda")
            torch.testing.assert_close(model(inputs), reference(inputs))
            model(inputs).sum().backward()
            reference(inputs).sum().backward()
            actual_optim = torch.optim.SGD(model.parameters(), lr=0.01)
            expected_optim = torch.optim.SGD(reference.parameters(), lr=0.01)
            actual_optim.step()
            expected_optim.step()
            actual_optim.zero_grad(set_to_none=True)
            model.to_device("cpu")
            model.to_device("cuda")
            torch.testing.assert_close(model(inputs), reference(inputs))
        finally:
            dist.destroy_process_group()

    def test_fsdp_padded_backing_identity_and_training(self, tmp_path: Path) -> None:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        # CPU HF reconstruction needs Gloo; CUDA training still uses NCCL.
        backend = "cpu:gloo,cuda:nccl"
        if "RANK" in os.environ:
            dist.init_process_group(backend)
        else:
            dist.init_process_group(backend, init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
        try:
            shared_paths = [str(tmp_path)]
            dist.broadcast_object_list(shared_paths, src=0)
            shared_path = Path(shared_paths[0])
            origin = shared_path / "origin"
            origin.mkdir(exist_ok=True)
            torch.manual_seed(42)
            model = TinyModel("cuda")
            reference = TinyModel("cuda")
            reference.load_state_dict(model.state_dict())
            mesh = init_device_mesh("cuda", (dist.get_world_size(),))
            fully_shard(model.first, mesh=mesh)
            fully_shard(model.last, mesh=mesh)
            fully_shard(model, mesh=mesh)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            expected = torch.optim.SGD(reference.parameters(), lr=0.01)
            identities = {name: id(param) for name, param in model.named_parameters()}
            inputs = torch.ones(2, 7, device="cuda")
            model._hf_path = origin
            for step in range(3):
                output = model(inputs)
                torch.testing.assert_close(output, reference(inputs))
                output.sum().backward()
                reference(inputs).sum().backward()
                optimizer.step()
                expected.step()
                gradients = {
                    name: _local(param.grad).detach().cpu().clone() for name, param in model.named_parameters()
                }
                snapshot = {name: _local(param).detach().cpu().clone() for name, param in model.named_parameters()}
                model.to_device("cpu")
                assert {name: id(param) for name, param in model.named_parameters()} == identities
                assert all(
                    param is current for param, current in zip(optimizer.param_groups[0]["params"], model.parameters())
                )
                for name, param in model.named_parameters():
                    torch.testing.assert_close(_local(param), snapshot[name])
                    torch.testing.assert_close(_local(param.grad), gradients[name])
                    if _local(param).numel():
                        assert _local(param).is_pinned()
                backings = []
                for child in (model.first, model.last):
                    for param in child._get_fsdp_state()._fsdp_param_group.fsdp_params:
                        backing = param._sharded_param_data
                        assert backing.device.type == "cpu" and backing.is_pinned()
                        assert backing.numel() == param.padded_sharded_param_size.numel()
                        assert (
                            backing.untyped_storage().data_ptr()
                            == param.sharded_param._local_tensor.untyped_storage().data_ptr()
                        )
                        backings.append(backing)
                assert len({tensor.untyped_storage().data_ptr() for tensor in backings}) == 1
                checkpoint = tmp_path / f"rank-{dist.get_rank()}.pt"
                torch.save(model.state_dict(), checkpoint)
                restored = torch.load(checkpoint, weights_only=False)
                for name, param in model.named_parameters():
                    torch.testing.assert_close(_local(restored[name]), snapshot[name])
                    assert restored[name].shape == param.shape
                    assert restored[name].placements == param.placements
                del restored, backings
                checkpoint_dir = shared_path / f"dcp-{step}"
                dcp.save({"model": model.state_dict()}, checkpoint_id=checkpoint_dir)
                with torch.no_grad():
                    for param in model.parameters():
                        _local(param).zero_()
                dcp.load({"model": model.state_dict()}, checkpoint_id=checkpoint_dir)
                for name, param in model.named_parameters():
                    torch.testing.assert_close(_local(param), snapshot[name])
                hf_dir = shared_path / f"hf-{step}"
                model.save_hf(hf_dir)
                if dist.get_rank() == 0:
                    exported: dict[str, torch.Tensor] = {}
                    for filename in hf_dir.glob("*.safetensors"):
                        exported.update(load_file(filename))
                    assert set(exported) == set(reference.state_dict())
                    for name, tensor in reference.state_dict().items():
                        expected_tensor = tensor.detach().cpu()
                        if expected_tensor.is_floating_point():
                            expected_tensor = expected_tensor.bfloat16()
                        torch.testing.assert_close(exported[name], expected_tensor)
                dist.barrier()
                model.to_device("cuda")
                optimizer.zero_grad(set_to_none=True)
                expected.zero_grad(set_to_none=True)
            torch.testing.assert_close(model(inputs), reference(inputs))
        finally:
            dist.destroy_process_group()

    def test_tilewise_wrapper_weights_pool_pinned_master_and_roundtrip(self, tmp_path: Path) -> None:
        # Tilewise wrapper 的主权重进入 pinned slab，DTensor spec 与 FSDP backing alias 保持，往返 CUDA 数值不变。
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        backend = "cpu:gloo,cuda:nccl"
        if "RANK" in os.environ:
            dist.init_process_group(backend)
        else:
            dist.init_process_group(backend, init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
        try:
            torch.manual_seed(42)
            dense = nn.Module()
            values = [torch.randn(8, 16, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
            for index, value in enumerate(values):
                weight = nn.Parameter(WeightWithDynamicTilewiseFloat8CastTensor(value, torch.float8_e4m3fn, (8, 16)))
                weight._precomputed_scale = torch.ones(1, 1, device="cuda")
                dense.register_parameter(f"w{index}", weight)
            dense.register_buffer(
                "b",
                WeightWithDynamicTilewiseFloat8CastTensor(
                    torch.ones(4, 8, device="cuda"),
                    torch.float8_e4m3fn,
                    (4, 8),
                    torch.full((1, 2), 2.0, device="cuda"),
                ),
            )
            dense_identities = {name: id(param) for name, param in dense.named_parameters()}
            offload_to_pinned_cpu(dense)
            torch.cuda.synchronize()
            assert {name: id(param) for name, param in dense.named_parameters()} == dense_identities
            for name, weight in dense.named_parameters():
                assert type(weight) is WeightWithDynamicTilewiseFloat8CastTensor
                assert weight._dtype == torch.float8_e4m3fn and weight._ori_shape == (8, 16)
                assert weight._tensor.device.type == "cpu" and weight._tensor.is_pinned()
            for (_, weight), value in zip(dense.named_parameters(), values, strict=True):
                torch.testing.assert_close(weight._tensor, value.cpu())
            assert dense.w0._tensor.untyped_storage().data_ptr() == dense.w1._tensor.untyped_storage().data_ptr()
            assert type(dense.b) is WeightWithDynamicTilewiseFloat8CastTensor
            assert dense.b._tensor.device.type == "cpu" and dense.b._tensor.is_pinned()
            assert dense.b._precomputed_scale is None
            torch.testing.assert_close(dense.b._tensor, torch.ones(4, 8))
            dense.to("cuda", non_blocking=True)
            torch.cuda.synchronize()
            for (_, weight), value in zip(dense.named_parameters(), values, strict=True):
                assert type(weight) is WeightWithDynamicTilewiseFloat8CastTensor
                assert weight._tensor.device.type == "cuda" and weight._tensor.dtype == torch.bfloat16
                torch.testing.assert_close(weight._tensor, value)
            assert type(dense.b) is WeightWithDynamicTilewiseFloat8CastTensor
            assert dense.b._tensor.device.type == "cuda"
            torch.testing.assert_close(dense.b._tensor.cpu(), torch.ones(4, 8))

            mesh = init_device_mesh("cuda", (dist.get_world_size(),))
            linear = TileWiseFloat8Linear(128, 128, bias=False, device="cuda")
            fully_shard(linear, mesh=mesh)
            group = linear._get_fsdp_state()._fsdp_param_group
            assert group is not None
            spec = linear.weight._spec
            identity = id(linear.weight)
            original = linear.weight._local_tensor._tensor.detach().cpu().clone()
            offload_to_pinned_cpu(linear)
            torch.cuda.synchronize()
            assert id(linear.weight) == identity and linear.weight._spec is spec
            local = linear.weight._local_tensor
            assert type(local) is WeightWithDynamicTilewiseFloat8CastTensor
            assert local._dtype == torch.float8_e4m3fn and local._ori_shape == (128, 128)
            assert local._tensor.device.type == "cpu" and local._tensor.is_pinned()
            torch.testing.assert_close(local._tensor, original)
            fsdp_param = group.fsdp_params[0]
            backing = fsdp_param._sharded_param_data
            assert type(backing) is WeightWithDynamicTilewiseFloat8CastTensor
            assert backing._tensor.is_pinned()
            assert backing._tensor.numel() == fsdp_param.padded_sharded_param_size.numel()
            assert backing._tensor.untyped_storage().data_ptr() == local._tensor.untyped_storage().data_ptr()
            linear.to("cuda", non_blocking=True)
            torch.cuda.synchronize()
            local = linear.weight._local_tensor
            assert type(local) is WeightWithDynamicTilewiseFloat8CastTensor
            assert local._tensor.device.type == "cuda"
            torch.testing.assert_close(local._tensor.cpu(), original)
        finally:
            dist.destroy_process_group()
