"""TrainEngine.load_dcp pre-3B 检查点 fail-fast 与 post-3B DCP 往返行为测试。

TestTrainEngineDcpCompatibilityGuard (GPU)
    test_load_dcp_rejects_pre_3b_flat_moe_and_hc_before_dcp_load: 旧版扁平 MoE/HC DCP 目录在调用 dcp.load 前抛带 from_hf 指引的 RuntimeError
    test_load_dcp_post_3b_roundtrip_restores_weights: post-3B 布局 DCP 经 save_dcp/load_dcp 往返后参数逐位一致
TestTrainEngineDcpCpuFailFast (CPU)
    test_cpu_load_dcp_invokes_guard_and_fails_before_dcp_load: CPU 无进程组下 load_dcp 先调用目录守卫并在 dcp.load 前抛 RuntimeError
    test_cpu_load_dcp_load_args_false_preserves_multi_group_hyperparams_and_guards_mismatch: 多 param_group 优化器 load_args=False 逐组保留当前超参与 saved params，组数不匹配抛 ValueError，且确认死类 HFCheckpointLoader 已删除
"""

import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import FSDPConfig
from xtuner.v1.config.optim import AdamWConfig
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.model.hf.checkpoint_io import assert_dcp_dir_not_pre_3b_legacy
from xtuner.v1.model.qwen3 import Qwen3MoEConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig


def _tiny_moe_config() -> Qwen3MoEConfig:
    return Qwen3MoEConfig(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=32),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        first_k_dense_replace=0,
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        balancing_loss_cfg=None,
        z_loss_cfg=None,
        compile_cfg=False,
        tie_word_embeddings=False,
    )


def _full_tensor(p: torch.Tensor) -> torch.Tensor:
    return p.full_tensor() if isinstance(p, DTensor) else p


@pytest.mark.gpu
class TestTrainEngineDcpCompatibilityGuard(DeterministicDDPTestCase):
    """验证 TrainEngine.load_dcp 拒绝 pre-3B DCP 键布局且完整兼容 post-3B DCP 往返。"""

    @property
    def world_size(self) -> int:
        return 1

    def _make_engine(self) -> TrainEngine:
        fsdp_cfg = FSDPConfig(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, reshard_after_forward=False)
        engine = TrainEngine(model_cfg=_tiny_moe_config(), optim_cfg=AdamWConfig(), fsdp_cfg=fsdp_cfg)
        engine.model.init_weights()
        return engine

    def test_load_dcp_rejects_pre_3b_flat_moe_and_hc_before_dcp_load(self) -> None:
        # 验证扁平 layers.0.experts / layers.0.gate 与扁平 hc_attn_fn 键均在 dcp.load 前被拦截且错误信息指向 from_hf
        self.create_pg("cuda")
        torch.cuda.set_device(0)
        engine = self._make_engine()
        legacy_payloads = (
            {
                "model.layers.0.experts.fused_w1w3.weight": torch.zeros(16, 64),
                "model.layers.0.gate.weight": torch.zeros(4, 64),
            },
            {"model.layers.0.hc_attn_fn": torch.zeros(4, 64)},
        )
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                for idx, flat_tensors in enumerate(legacy_payloads):
                    ckpt_dir = Path(tmp_dir) / f"pre3b_{idx}"
                    dcp.save(flat_tensors, checkpoint_id=ckpt_dir)
                    with (
                        patch(
                            "xtuner.v1.engine.train_engine.dcp.load",
                            side_effect=AssertionError("dcp.load must not run for pre-3B checkpoints"),
                        ),
                        pytest.raises(RuntimeError, match=r"Pre-3B DCP.*from_hf"),
                    ):
                        engine.load_dcp(ckpt_dir, load_states=False, load_args=False)
        finally:
            dist.destroy_process_group()

    def test_load_dcp_post_3b_roundtrip_restores_weights(self) -> None:
        # 验证 post-3B .mlp.experts./.mlp.gate. 布局 save_dcp 后能正常通过守卫并 load_dcp 精确还原权重
        self.create_pg("cuda")
        torch.cuda.set_device(0)
        engine = self._make_engine()
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                ckpt_dir = Path(tmp_dir) / "post3b"
                engine.save_dcp(ckpt_dir, save_optimizer=False)
                snapshot = {k: _full_tensor(p.detach()).clone() for k, p in engine.model.named_parameters()}
                assert any(".mlp.experts." in k for k in snapshot) and any(".mlp.gate." in k for k in snapshot)

                with torch.no_grad():
                    for p in engine.model.parameters():
                        p.add_(1.0)
                engine.load_dcp(ckpt_dir, load_states=False, load_args=False)

                for name, p in engine.model.named_parameters():
                    torch.testing.assert_close(_full_tensor(p.detach()), snapshot[name], rtol=0, atol=0)
        finally:
            dist.destroy_process_group()


class TestTrainEngineDcpCpuFailFast:
    """纯 CPU 验证 TrainEngine.load_dcp 先执行 pre-3B 目录守卫且不进入 dcp.load。"""

    def test_cpu_load_dcp_invokes_guard_and_fails_before_dcp_load(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # 验证 CPU 无分布式进程组时 load_dcp 委托真实目录守卫并在 dcp.load 前抛出 RuntimeError
        ckpt_dir = tmp_path / "cpu_pre3b"
        dcp.save({"model.layers.0.experts.fused_w1w3.weight": torch.zeros(8, 64)}, checkpoint_id=ckpt_dir)

        calls: list[Path] = []

        def spy_guard(weights_dir: str | Path) -> None:
            calls.append(Path(weights_dir))
            assert_dcp_dir_not_pre_3b_legacy(weights_dir)

        def forbidden_dcp_load(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("dcp.load must not be called for pre-3B checkpoints")

        monkeypatch.setattr("xtuner.v1.engine.train_engine.assert_dcp_dir_not_pre_3b_legacy", spy_guard)
        monkeypatch.setattr("xtuner.v1.engine.train_engine.dcp.load", forbidden_dcp_load)

        engine = object.__new__(TrainEngine)
        with pytest.raises(RuntimeError, match=r"Pre-3B DCP.*from_hf"):
            TrainEngine.load_dcp(engine, ckpt_dir, load_states=False, load_args=False)
        assert calls == [ckpt_dir]

    def test_cpu_load_dcp_load_args_false_preserves_multi_group_hyperparams_and_guards_mismatch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # 验证 F8.2/F9.1：TrainEngine 模块不再保留死类 HFCheckpointLoader；load_dcp(load_args=False) 兼容多 param_group（如 Muon）并校验组数一致
        import xtuner.v1.engine.train_engine as engine_mod

        assert not hasattr(engine_mod, "HFCheckpointLoader")

        p0 = torch.nn.Parameter(torch.randn(4, 4))
        p1 = torch.nn.Parameter(torch.randn(4))
        opt = torch.optim.AdamW(
            [
                {"params": [p0], "lr": 1e-2, "weight_decay": 0.1, "betas": (0.85, 0.95)},
                {"params": [p1], "lr": 3e-4, "weight_decay": 0.0, "betas": (0.9, 0.999)},
            ]
        )

        class _StubModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w0 = p0
                self.w1 = p1

        ckpt_dir = tmp_path / "post3b_multigroup"
        dcp.save({"model.w0": p0.detach(), "model.w1": p1.detach()}, checkpoint_id=ckpt_dir)

        captured_optim_sd: dict[str, Any] = {}

        def _fake_dcp_load(*, state_dict: dict[str, Any], **kwargs: Any) -> None:
            # 模拟从旧 checkpoint 读入不同的超参（与当前 optimizer 超参不同）
            pgs_in = state_dict["optimizer"]["param_groups"]
            pgs_in[0]["lr"] = 9e-1
            pgs_in[0]["weight_decay"] = 0.5
            pgs_in[0]["extra_legacy_key"] = "drop_me"
            if len(pgs_in) > 1:
                pgs_in[1]["lr"] = 8e-1
                pgs_in[1]["weight_decay"] = 0.25

        def _fake_set_optim(model: Any, optimizer: Any, *, optim_state_dict: dict[str, Any], options: Any) -> None:
            captured_optim_sd.clear()
            captured_optim_sd.update(optim_state_dict)

        monkeypatch.setattr(engine_mod.dcp, "load", _fake_dcp_load)
        monkeypatch.setattr(engine_mod, "set_model_state_dict", lambda *a, **k: None)
        monkeypatch.setattr(engine_mod, "set_optimizer_state_dict", _fake_set_optim)

        engine = object.__new__(TrainEngine)
        engine.model = _StubModel()  # type: ignore[assignment]
        engine.optimizer = opt  # type: ignore[assignment]
        engine.has_freeze_params = False
        engine._collect_dcp_logical_rows = lambda: {}  # type: ignore[method-assign]
        engine._get_dcp_state_dict = lambda **kw: {  # type: ignore[method-assign]
            "model": {"w0": p0.detach(), "w1": p1.detach()},
            "optimizer": {
                "state": {"w0": {"step": torch.tensor(5.0)}, "w1": {"step": torch.tensor(5.0)}},
                "param_groups": [
                    {"params": ["w0"], "lr": 1e-2, "weight_decay": 0.1},
                    {"params": ["w1"], "lr": 3e-4, "weight_decay": 0.0},
                ],
            },
        }

        TrainEngine.load_dcp(engine, ckpt_dir, load_states=True, load_args=False)
        pgs = captured_optim_sd["param_groups"]
        assert len(pgs) == 2
        assert pgs[0]["params"] == ["w0"] and pgs[0]["lr"] == 1e-2 and pgs[0]["weight_decay"] == 0.1
        assert pgs[0]["betas"] == (0.85, 0.95) and "extra_legacy_key" not in pgs[0]
        assert pgs[1]["params"] == ["w1"] and pgs[1]["lr"] == 3e-4 and pgs[1]["weight_decay"] == 0.0
        assert pgs[1]["betas"] == (0.9, 0.999)

        # 组数不匹配时显式抛 ValueError
        engine._get_dcp_state_dict = lambda **kw: {  # type: ignore[method-assign]
            "model": {"w0": p0.detach()},
            "optimizer": {"state": {}, "param_groups": [{"params": ["w0"], "lr": 1e-2}]},
        }
        with pytest.raises(ValueError, match="param_groups"):
            TrainEngine.load_dcp(engine, ckpt_dir, load_states=True, load_args=False)
