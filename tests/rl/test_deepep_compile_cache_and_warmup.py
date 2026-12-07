"""CPU coverage for rank-local caches, critic warmup and DeepEP diagnostics."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from ray._raylet import PlacementGroupID
from ray.util.placement_group import PlacementGroup

from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.critic_worker import CriticWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch
from xtuner.v1.rl.utils.ray_accelerator_worker import AutoAcceleratorWorkers


CACHE_DIRS = {
    "TRITON_CACHE_DIR": "triton",
    "TILELANG_CACHE_DIR": "tilelang",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "PYTORCH_KERNEL_CACHE_PATH": "torch_kernels",
}


@pytest.fixture
def cache_actor(monkeypatch):
    for variable in (*CACHE_DIRS, "XTUNER_COMPILE_CACHE_DIR", "XTUNER_PER_RANK_CACHE_ROOT"):
        monkeypatch.delenv(variable, raising=False)
    runtime_env = {"working_dir": "/tmp/demo", "env_vars": {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}}
    monkeypatch.setattr(AutoAcceleratorWorkers, "get_device_type", lambda _: "GPU")
    monkeypatch.setattr(AutoAcceleratorWorkers, "get_spmd_info", lambda _: ([3, 1], "127.0.0.1", 29500, 2))
    return Mock(_default_options={"runtime_env": runtime_env})


@pytest.mark.parametrize("cache_root", [None, "/tmp/custom_rank_cache"])
def test_placement_group_workers_get_rank_local_caches(cache_actor, monkeypatch, cache_root):
    if cache_root is not None:
        monkeypatch.setenv("XTUNER_PER_RANK_CACHE_ROOT", cache_root)
    root = cache_root or "/tmp"
    runtime_env = cache_actor._default_options["runtime_env"]
    groups = [PlacementGroup(PlacementGroupID.from_random()) for _ in range(2)]
    for pg in groups:
        workers, rank_bundles = AutoAcceleratorWorkers.from_placement_group(cache_actor, {}, pg)
        assert len(workers) == 2
        assert rank_bundles == [(0, 3), (1, 1)]
    for index, call in enumerate(cache_actor.options.call_args_list):
        pg, rank = groups[index // 2], index % 2
        assert call.kwargs["runtime_env"] == {
            **runtime_env,
            "env_vars": runtime_env["env_vars"]
            | {
                name: f"{root}/cache_pg_{pg.id.hex()}/rank_{rank}/{directory}"
                for name, directory in CACHE_DIRS.items()
            },
        }
    paths = [call.kwargs["runtime_env"]["env_vars"]["TRITON_CACHE_DIR"] for call in cache_actor.options.call_args_list]
    assert len(set(paths)) == 4
    assert runtime_env["env_vars"] == {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}


@pytest.mark.parametrize("source", ["actor", "process"])
@pytest.mark.parametrize("name", CACHE_DIRS)
def test_explicit_compiler_cache_wins_over_rank_default(cache_actor, monkeypatch, source, name):
    monkeypatch.setenv(name, "/process/explicit")
    if source == "actor":
        cache_actor._default_options["runtime_env"]["env_vars"][name] = "/actor/explicit"
    pg = PlacementGroup(PlacementGroupID.from_random())
    AutoAcceleratorWorkers.from_placement_group(cache_actor, {}, pg)
    for rank, call in enumerate(cache_actor.options.call_args_list):
        env = call.kwargs["runtime_env"]["env_vars"]
        assert env[name] == f"/{source}/explicit"
        for other, directory in CACHE_DIRS.items():
            if other != name:
                assert env[other] == f"/tmp/cache_pg_{pg.id.hex()}/rank_{rank}/{directory}"


@pytest.mark.parametrize("source", ["actor", "process"])
def test_shared_compile_cache_keeps_import_time_defaults(cache_actor, monkeypatch, source):
    monkeypatch.setenv("XTUNER_COMPILE_CACHE_DIR", "/process/shared")
    if source == "actor":
        cache_actor._default_options["runtime_env"]["env_vars"]["XTUNER_COMPILE_CACHE_DIR"] = "/actor/shared"
    monkeypatch.setenv("TRITON_CACHE_DIR", "/explicit/triton")
    pg = PlacementGroup(PlacementGroupID.from_random())
    AutoAcceleratorWorkers.from_placement_group(cache_actor, {}, pg)
    for rank, call in enumerate(cache_actor.options.call_args_list):
        env = call.kwargs["runtime_env"]["env_vars"]
        assert env["XTUNER_COMPILE_CACHE_DIR"] == f"/{source}/shared"
        assert env["TRITON_CACHE_DIR"] == "/explicit/triton"
        # 共享根已传入 actor，未显式配置的路径交给 xtuner.v1 导入时派生。
        assert "TILELANG_CACHE_DIR" not in env
        assert "TORCHINDUCTOR_CACHE_DIR" not in env
        assert env["PYTORCH_KERNEL_CACHE_PATH"] == f"/tmp/cache_pg_{pg.id.hex()}/rank_{rank}/torch_kernels"


@pytest.mark.parametrize("use_3d_position_ids", [False, True])
def test_first_value_collection_warms_up_before_real_packs(monkeypatch, use_3d_position_ids):
    from xtuner.v1.module.dispatcher.deepep import DeepEPDispatcher

    critic = CriticWorker.__new__(CriticWorker)
    critic.sp_mesh = SimpleNamespace(size=lambda: 1)
    critic.device = torch.device("cpu")
    critic.config = SimpleNamespace()
    calls = []

    def model(*, seq_ctx, loss_ctx):
        calls.append((seq_ctx.input_ids.shape, seq_ctx.position_ids.shape, DeepEPDispatcher._pack_ordinal))
        return SimpleNamespace(logits=torch.zeros(1, seq_ctx.input_ids.shape[1], 1))

    critic.engine = SimpleNamespace(model=model, _maybe_precompute_float8_dynamic_scale_for_fsdp=Mock())
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: calls.append("barrier"))
    batch = TrainBatch(
        [],
        RankPlan(global_indices=(), steps=(((),),)),
        {
            "rollout_idx": 0,
            "use_3d_position_ids": use_3d_position_ids,
            "pack_loss_keys": [],
            "has_routed_experts": False,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=16,
        model_cfg=SimpleNamespace(),
        teacher_loss_keys=[],
        distillation_config=None,
    )

    critic.collect_values(batch, return_values=False)
    critic.collect_values(batch, return_values=False)

    positions = (3, 1, 16) if use_3d_position_ids else (1, 16)
    assert calls == [((1, 16), positions, None), "barrier", ((1, 16), positions, 0), ((1, 16), positions, 0)]
    assert DeepEPDispatcher._pack_ordinal is None

    failure = RuntimeError("critic forward failed")
    critic.engine.model = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        critic.collect_values(batch, return_values=False)
    assert caught.value is failure
    assert DeepEPDispatcher._pack_ordinal is None


def test_deepep_dispatch_logs_host_metadata_and_reraises(monkeypatch):
    from xtuner.v1.module.dispatcher import deepep

    dispatcher = deepep.DeepEPDispatcher.__new__(deepep.DeepEPDispatcher)
    dispatcher._virtual_n_experts = 16
    dispatcher._process_group = Mock()
    dispatcher._layer_idx = 7
    monkeypatch.setattr(deepep.DeepEPDispatcher, "_pack_ordinal", 3, raising=False)
    failure = RuntimeError("boom-deepep")
    monkeypatch.setattr(deepep, "_async_dispatch", Mock(side_effect=failure))
    monkeypatch.setattr(deepep, "time", SimpleNamespace(monotonic_ns=Mock(side_effect=[123, 456])))
    log_error = Mock()
    monkeypatch.setattr(deepep.logger, "error", log_error)
    topk_weights = torch.ones(2, 2)
    pre_dispatched = {
        "hidden_states": torch.zeros(2, 4),
        "topk_ids": torch.zeros(2, 2, dtype=torch.long),
        "topk_weights": topk_weights,
        "forward_finished_event": None,
        "backward_previous_event": None,
    }

    with pytest.raises(RuntimeError) as caught:
        dispatcher.dispatch(pre_dispatched=pre_dispatched, topk_weights=topk_weights)

    assert caught.value is failure
    log_error.assert_called_once()
    message = log_error.call_args.args[0]
    for field in (
        "pack_ordinal=3",
        "layer_idx=7",
        "dispatch_seq=1",
        "enter_monotonic_ns=123",
        "err_monotonic_ns=456",
        "boom-deepep",
    ):
        assert field in message
