import shutil
import tempfile
import weakref
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, get_optimizer_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.testing._internal.common_distributed import DistributedTestBase

import xtuner.v1.engine.train_engine as train_engine_module
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.patch import InterleavedShardSavePlanner


@pytest.fixture(autouse=True)
def cpu_peak_memory_stats():
    with patch.multiple(torch.cpu, reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0, create=True):
        yield


def _build_engine(*, lr: float, eps: float, mesh=None) -> TrainEngine:
    engine = TrainEngine.__new__(TrainEngine)
    engine.model = torch.nn.Linear(3, 2)
    if mesh is not None:
        fully_shard(engine.model, mesh=mesh)
    engine.optimizer = torch.optim.AdamW(engine.model.parameters(), lr=lr, eps=eps)
    engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=False)
    engine.has_freeze_params = False
    engine._async_checkpoint_pg = None
    engine._async_state_dict_cache = None
    return engine


def _optimizer_state(engine: TrainEngine) -> dict:
    return get_optimizer_state_dict(
        engine.model,
        engine.optimizer,
        options=StateDictOptions(cpu_offload=True),
    )


def _save_checkpoint(engine: TrainEngine, path: Path, *, save_optimizer: bool = True) -> None:
    state_dict = {"model": get_model_state_dict(engine.model)}
    if save_optimizer:
        state_dict["optimizer"] = _optimizer_state(engine)
    dcp.save(
        state_dict,
        checkpoint_id=path,
        planner=InterleavedShardSavePlanner(),
    )


def _assert_nested_equal(actual, expected) -> None:
    if isinstance(expected, DTensor):
        assert actual.placements == expected.placements
        _assert_nested_equal(actual.to_local(), expected.to_local())
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def _step(engine: TrainEngine) -> None:
    for param in engine.model.parameters():
        if param.requires_grad:
            param.grad = torch.ones_like(param)
    engine.optimizer.step()
    engine.optimizer.zero_grad()


@pytest.mark.parametrize(
    "load_states,load_args",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_two_stage_load_preserves_optimizer_switches(tmp_path, load_states, load_args):
    source = _build_engine(lr=1e-2, eps=1e-7)
    _step(source)
    checkpoint = tmp_path / "checkpoint"
    _save_checkpoint(source, checkpoint)
    checkpoint_optimizer_state = _optimizer_state(source)

    target = _build_engine(lr=1e-1, eps=1e-5)
    _step(target)
    _step(target)
    initial_optimizer_state = deepcopy(_optimizer_state(target))

    target.load_dcp(checkpoint, load_states=load_states, load_args=load_args)

    for source_param, target_param in zip(source.model.parameters(), target.model.parameters()):
        torch.testing.assert_close(target_param, source_param, rtol=0, atol=0)

    if load_states:
        actual_state = _optimizer_state(target)
        _assert_nested_equal(actual_state["state"], checkpoint_optimizer_state["state"])
    elif load_args:
        assert not target.optimizer.state
    else:
        _assert_nested_equal(_optimizer_state(target), initial_optimizer_state)

    expected_args = checkpoint_optimizer_state if load_args else initial_optimizer_state
    for key in ("lr", "eps"):
        assert target.optimizer.param_groups[0][key] == expected_args["param_groups"][0][key]


@pytest.mark.parametrize("load_options", [{}, {"load_states": False, "load_args": False}])
def test_model_only_checkpoint_skips_optimizer(tmp_path, load_options):
    source = _build_engine(lr=1e-2, eps=1e-7)
    checkpoint = tmp_path / "model_only"
    _save_checkpoint(source, checkpoint, save_optimizer=False)

    target = _build_engine(lr=1e-1, eps=1e-5)
    _step(target)
    initial_optimizer_state = deepcopy(_optimizer_state(target))

    target.load_dcp(checkpoint, **load_options)

    for source_param, target_param in zip(source.model.parameters(), target.model.parameters()):
        torch.testing.assert_close(target_param, source_param, rtol=0, atol=0)
    _assert_nested_equal(_optimizer_state(target), initial_optimizer_state)


def test_cold_optimizer_initialization_preserves_checkpoint_weights(tmp_path):
    source = _build_engine(lr=1e-2, eps=1e-7)
    _step(source)
    checkpoint = tmp_path / "checkpoint"
    _save_checkpoint(source, checkpoint)

    target = _build_engine(lr=1e-1, eps=0)
    target.load_dcp(checkpoint, load_args=False)

    _assert_nested_equal(target.model.state_dict(), source.model.state_dict())
    _assert_nested_equal(_optimizer_state(target)["state"], _optimizer_state(source)["state"])
    assert target.optimizer.param_groups[0]["eps"] == 0


@pytest.mark.parametrize("load_optimizer", [True, False])
def test_dcp_staging_tensors_do_not_overlap(tmp_path, load_optimizer, monkeypatch):
    source = _build_engine(lr=1e-2, eps=1e-7)
    checkpoint = tmp_path / "checkpoint"
    _save_checkpoint(source, checkpoint)
    target = _build_engine(lr=1e-1, eps=1e-5)
    events: list[str] = []
    staging = []

    def collect(kind, tensor, options):
        assert options.cpu_offload
        assert all(ref() is None for ref in staging), "earlier DCP staging tensor is still live"
        staging.append(weakref.ref(tensor))
        events.append(f"collect:{kind}")

    # Simulate offload copies even though CPU-only PyTorch can reuse the live tensors.
    def get_model_copy(model, *, options):
        state = {name: tensor.clone() for name, tensor in get_model_state_dict(model, options=options).items()}
        collect("model", state["weight"], options)
        return state

    def get_optimizer_copy(model, optimizer, *, options):
        state = deepcopy(get_optimizer_state_dict(model, optimizer, options=options))
        collect("optimizer", state["state"]["weight"]["exp_avg"], options)
        return state

    load = dcp.load
    set_optimizer = train_engine_module.set_optimizer_state_dict

    def track_load(*, state_dict, checkpoint_id, planner):
        (kind,) = state_dict
        events.append(f"load:{kind}")
        return load(state_dict=state_dict, checkpoint_id=checkpoint_id, planner=planner)

    def set_optimizer_copy(model, optimizer, *, optim_state_dict, options):
        # Simulate the CPU staging copy becoming a separate live optimizer buffer.
        return set_optimizer(model, optimizer, optim_state_dict=deepcopy(optim_state_dict), options=options)

    def track_trim():
        assert all(ref() is None for ref in staging)
        events.append("trim")

    monkeypatch.setattr(train_engine_module, "get_model_state_dict", get_model_copy)
    monkeypatch.setattr(train_engine_module, "get_optimizer_state_dict", get_optimizer_copy)
    monkeypatch.setattr(dcp, "load", track_load)
    monkeypatch.setattr(train_engine_module, "set_optimizer_state_dict", set_optimizer_copy)
    monkeypatch.setattr(train_engine_module, "trim_memory", track_trim)

    target.load_dcp(checkpoint, load_states=load_optimizer, load_args=load_optimizer)

    expected = []
    if load_optimizer:
        expected += ["collect:optimizer", "load:optimizer", "trim"]
    expected += ["collect:model", "load:model", "trim"]
    assert events == expected
    _assert_nested_equal(target.model.state_dict(), source.model.state_dict())


def test_frozen_parameters_omitted_from_checkpoint(tmp_path):
    source = _build_engine(lr=1e-2, eps=1e-7)
    target = _build_engine(lr=1e-1, eps=1e-5)
    for engine in (source, target):
        engine.model.bias.requires_grad_(False)
        engine.model_cfg.dcp_ignore_frozen_params = engine.has_freeze_params = True
    _step(source)
    checkpoint = tmp_path / "checkpoint"
    dcp.save(
        {
            "model": get_model_state_dict(source.model, options=StateDictOptions(ignore_frozen_params=True)),
            "optimizer": _optimizer_state(source),
        },
        checkpoint_id=checkpoint,
    )
    initial_bias = target.model.bias.detach().clone()

    target.load_dcp(checkpoint)

    _assert_nested_equal(target.model.weight, source.model.weight)
    _assert_nested_equal(target.model.bias, initial_bias)
    _assert_nested_equal(_optimizer_state(target), _optimizer_state(source))


class TestTwoRankDCPResume(DistributedTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @patch.multiple(torch.cpu, reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0, create=True)
    def test_two_stage_load_synchronizes_across_gloo_ranks(self):
        dist.init_process_group(
            "gloo",
            init_method=f"file://{self.file_name}",
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=15),
        )
        tmpdir = tempfile.mkdtemp() if self.rank == 0 else None
        syncdir = [tmpdir]
        dist.broadcast_object_list(syncdir, src=0)
        checkpoint = Path(syncdir[0]) / "checkpoint"
        try:
            mesh = init_device_mesh("cpu", (self.world_size,))
            torch.manual_seed(1234)
            source = _build_engine(lr=1e-2, eps=1e-7, mesh=mesh)
            _step(source)
            source.save_dcp(checkpoint)
            expected_optimizer_state = _optimizer_state(source)

            target = _build_engine(lr=1e-1, eps=1e-5, mesh=mesh)
            target.load_dcp(checkpoint)

            _assert_nested_equal(target.model.state_dict(), source.model.state_dict())
            _assert_nested_equal(_optimizer_state(target), expected_optimizer_state)

            def fail_optimizer_load(optimizer, state_dict):
                raise ValueError("optimizer apply rejected")

            if self.rank == 0:
                target.optimizer.register_load_state_dict_pre_hook(fail_optimizer_load)
            error_type = ValueError if self.rank == 0 else RuntimeError
            with pytest.raises(error_type, match="optimizer apply rejected"):
                target.load_dcp(checkpoint)
            dist.barrier()
        finally:
            if self.rank == 0:
                shutil.rmtree(syncdir[0])
            dist.destroy_process_group()

    @patch.multiple(torch.cpu, reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0, create=True)
    def test_model_dcp_load_failure_synchronizes_across_gloo_ranks(self):
        dist.init_process_group(
            "gloo",
            init_method=f"file://{self.file_name}",
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=15),
        )
        tmpdir = tempfile.mkdtemp() if self.rank == 0 else None
        syncdir = [tmpdir]
        dist.broadcast_object_list(syncdir, src=0)
        checkpoint = Path(syncdir[0]) / "checkpoint"
        try:
            mesh = init_device_mesh("cpu", (self.world_size,))
            torch.manual_seed(1234)
            source = _build_engine(lr=1e-2, eps=1e-7, mesh=mesh)
            _step(source)
            source.save_dcp(checkpoint)
            target = _build_engine(lr=1e-1, eps=1e-5, mesh=mesh)

            real_load = dcp.load

            # Raise only after the real load finished so both ranks keep the same
            # collective sequence inside dcp.load; the injected error still leaves
            # rank 0 inside the model load stage of load_dcp.
            def fail_model_load_on_rank0(*, state_dict, checkpoint_id, planner):
                result = real_load(state_dict=state_dict, checkpoint_id=checkpoint_id, planner=planner)
                if "model" in state_dict and self.rank == 0:
                    raise FileNotFoundError("simulated shard read failure")
                return result

            # A single rank failing inside the dcp.load stage must surface as a
            # synchronized error on both ranks instead of the peers waiting at the
            # next barrier.
            with patch.object(train_engine_module.dcp, "load", fail_model_load_on_rank0):
                error_type = FileNotFoundError if self.rank == 0 else RuntimeError
                with pytest.raises(error_type, match="simulated shard read failure"):
                    target.load_dcp(checkpoint)
            dist.barrier()
        finally:
            if self.rank == 0:
                shutil.rmtree(syncdir[0])
            dist.destroy_process_group()
