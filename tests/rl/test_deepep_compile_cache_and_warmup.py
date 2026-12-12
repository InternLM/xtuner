"""CPU coverage for rank-local caches and critic warmup."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from ray._raylet import PlacementGroupID
from ray.util.placement_group import PlacementGroup

from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.rollout import worker as rollout_worker_module
from xtuner.v1.rl.rollout.worker import RolloutWorker
from xtuner.v1.rl.trainer.critic_worker import CriticWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch
from xtuner.v1.rl.utils.ray_accelerator_worker import AutoAcceleratorWorkers, SingleAcceleratorWorker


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


def test_worker_init_creates_pytorch_kernel_cache_dir(monkeypatch, tmp_path):
    train_cache_dir = tmp_path / "train" / "rank_0" / "torch_kernels"
    monkeypatch.setenv("PYTORCH_KERNEL_CACHE_PATH", str(train_cache_dir))
    monkeypatch.setattr(SingleAcceleratorWorker, "setup_distributed", lambda *args: None)
    SingleAcceleratorWorker({}, 0, "127.0.0.1", 29500, 1)
    assert train_cache_dir.is_dir()

    rollout_cache_dir = tmp_path / "rollout" / "rank_0" / "torch_kernels"
    monkeypatch.setenv("PYTORCH_KERNEL_CACHE_PATH", str(rollout_cache_dir))
    monkeypatch.setattr(rollout_worker_module, "get_logger", lambda **kwargs: Mock())
    monkeypatch.setattr(rollout_worker_module.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Mock())
    monkeypatch.setattr(rollout_worker_module, "get_eos_token", lambda _: 0)

    class _DummyRolloutWorker(RolloutWorker):
        @classmethod
        def build_rollout_topology(cls, *args, **kwargs):
            raise NotImplementedError

    rollout_cfg = SimpleNamespace(
        skip_load_weights=True,
        rollout_timeout=1.0,
        worker_log_dir=None,
        tokenizer_path="dummy",
        enable_return_routed_experts=False,
        model_path="dummy",
        model_dump_json=lambda indent=2: "{}",
    )
    _DummyRolloutWorker(rollout_cfg, 0, "127.0.0.1", 29500, 1)
    assert rollout_cache_dir.is_dir()


@pytest.mark.parametrize("use_3d_position_ids", [False, True])
def test_first_value_collection_warms_up_before_real_packs(monkeypatch, use_3d_position_ids):
    critic = CriticWorker.__new__(CriticWorker)
    critic.sp_mesh = SimpleNamespace(size=lambda: 1)
    critic.device = torch.device("cpu")
    critic.config = SimpleNamespace()
    calls = []

    def model(*, seq_ctx, loss_ctx):
        calls.append((seq_ctx.input_ids.shape, seq_ctx.position_ids.shape))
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
    assert calls == [((1, 16), positions), "barrier", ((1, 16), positions), ((1, 16), positions)]

    failure = RuntimeError("critic forward failed")
    critic.engine.model = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        critic.collect_values(batch, return_values=False)
    assert caught.value is failure
