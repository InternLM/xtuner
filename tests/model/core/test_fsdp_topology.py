"""``model_core`` F2 绑权参数身份、循环调度预取与 FSDPSharder/FSDPBlockGroup 契约测试。

- TestF2TiedIdentityAndLoopedPrefetch
  - test_tied_dense_and_moe_preserve_param_identity_across_build_meta_and_fully_shard, test_tied_moe_fp32_lm_head_pins_both_embed_and_head, test_materialize_meta_preserving_ties_rebinds_nested_backbone, test_looped_schedule_skips_ambiguous_static_prefetch, test_fp32_cast_preserves_tied_param_identity, test_replicate_other_params_dedups_tied_params, test_looped_schedule_monotonic_step_and_unique_router_keys, test_wire_prefetch_guards_looped_schedule_end
- TestFSDPTopologyAndSelectiveAC
  - test_selective_ac_policy_fn_fwd_bwd_parity_and_clean_state_dict, test_should_recompute_skips_last_only_for_moe_or_draft, test_layer_activation_checkpoint_override, test_iter_draft_stages_sharding_budget_and_prefetch, test_cycle_safe_prefetch_skips_loop_back_edges, test_multi_branch_schedule_prefetch_no_overwrite, test_custom_draft_stages_sharded_with_policy_fn, test_frozen_dense_mtp_excluded_from_active_draft_budget, test_deepclass_zero_backpointers_block_group_cast_shuffle_and_ignored_fp32, test_parallel_topology_divisibility_prefetch_filter_and_nested_base_model
  - test_recompute_last_layer_default_and_moe_groups, test_recompute_last_layer_draft_and_partial_budget_groups, test_recompute_last_layer_checkpoint_wrapper_fwd_bwd_parity, test_recompute_last_layer_fully_shard_gloo_1rank
"""

from __future__ import annotations

import socket
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from test_base_and_purity import (
    _dense_cfg,
    _dense_config,
    _isolate_compiled_method_cache,  # noqa: F401
    _tiny_moe_config,
    _TinyModel,
)
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import CheckpointPolicy

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import AuxLossConfig
from xtuner.v1.model.core import (
    DraftHead,
    DraftHeadOutput,
    TransformerConfig,
)
from xtuner.v1.model.core import runtime_compile as ckpt_utils
from xtuner.v1.model.core.backbone import Dense, TransformerBackbone
from xtuner.v1.model.core.fsdp import (
    FSDPBlockGroup,
    FSDPSharder,
    FSDPShardPlan,
    ParallelTopology,
    build_backbone_block_groups,
    cast_trainable_params_to_fp32_preserving_ties,
    materialize_meta_preserving_ties,
)
from xtuner.v1.model.core.moe_runtime import MoERuntime
from xtuner.v1.model.core.runtime_compile import unwrap_checkpoint
from xtuner.v1.model.core.stack_hooks import StackHooks
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer import (
    LayerForwardOutput,
)
from xtuner.v1.module.decoder_layer.contract import DecoderLayerContract, PositionEmbeddings
from xtuner.v1.module.mtp import MTPConfig


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def _gloo_1rank():
    import os

    prev = {k: os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT")}
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# fmt: off
class _ToyRope(nn.Module):
    def __init__(self, theta: float) -> None:
        super().__init__()
        self.theta = theta
        self.calls = 0

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> PositionEmbeddings:
        self.calls += 1
        ang = position_ids.float().unsqueeze(-1) / self.theta
        return torch.cos(ang).to(dtype=x.dtype), torch.sin(ang).to(dtype=x.dtype)
# fmt: on


class _PosLayer(DecoderLayerContract):
    def __init__(self, hidden: int, layer_idx: int, layer_type: str = "default") -> None:
        super().__init__()
        self.lin = nn.Linear(hidden, hidden, bias=False)
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.received_pos: PositionEmbeddings | None = None
        self.last_pos_list: list[Any] = []

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: Any = None,
        static_meta: Any = None,
        carry: Any = None,
    ) -> Any:
        if isinstance(hidden_states, list):
            pos_list = (
                position_embeddings
                if isinstance(position_embeddings, list)
                else [position_embeddings] * len(hidden_states)
            )
            self.last_pos_list = pos_list
            return [LayerForwardOutput(self._single(h, p)) for h, p in zip(hidden_states, pos_list)]
        return LayerForwardOutput(self._single(hidden_states, position_embeddings))

    def _single(self, h: torch.Tensor, pos: PositionEmbeddings | None) -> torch.Tensor:
        self.received_pos = pos
        out = self.lin(h)
        if pos is not None:
            out = out + pos[0]
        return out


class _ListDraftHead(DraftHead):
    """Minimal DraftHead over an nn.ModuleList of stages for FSDP/AC/prefetch
    topology tests."""

    def __init__(self, stages: list[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(stages)

    def iter_stages(self) -> list[nn.Module]:
        return list(self.layers)

    def fsdp_block_group(
        self,
        *,
        is_moe: bool,
        num_layers: int,
        stage_ac: frozenset[int],
        default_reshard: bool,
        compile_ac: bool,
        preserve_rng: bool,
    ) -> Any:
        from xtuner.v1.module.decoder_layer.draft_head import DraftFSDPGroupSpec

        return DraftFSDPGroupSpec(
            blocks=self.layers,
            recompute_block_indices=stage_ac,
            reshard_after_forward=default_reshard,
            last_block_reshard_after_forward=False,
            prefetch=True,
            compile_ac_fullgraph_false=compile_ac,
            preserve_rng_state=preserve_rng,
            layer_idx_offset=num_layers,
        )

    def forward_draft(self, **kwargs: Any) -> DraftHeadOutput:
        return DraftHeadOutput()


class _TinyBackbone(TransformerBackbone):
    """Minimal TransformerBackbone with configurable rotary and parallel draft
    mtp."""

    def __init__(self, config: TransformerConfig, *, rotary_kind: str = "single", n_mtp_stages: int = 0):
        self._rotary_kind = rotary_kind
        super().__init__(config)
        self._mtp_draft: _ListDraftHead | None = (
            _ListDraftHead([_PosLayer(config.hidden_size, config.num_hidden_layers + i) for i in range(n_mtp_stages)])
            if n_mtp_stages > 0
            else None
        )
        self.mtp: nn.ModuleList | None = self._mtp_draft.layers if self._mtp_draft is not None else None

    def get_draft_head(self) -> DraftHead | None:
        return self._mtp_draft if self._mtp_draft is not None else super().get_draft_head()

    def build_layers(self, config: TransformerConfig) -> nn.ModuleDict:
        types = cast(Any, config.layers_type)
        return nn.ModuleDict(
            {str(i): _PosLayer(config.hidden_size, i, layer_type=types[i]) for i in range(config.num_hidden_layers)}
        )

    def build_rotary_embedding(self, config: TransformerConfig):
        if self._rotary_kind == "nope":
            return None
        if self._rotary_kind == "moddict":
            return nn.ModuleDict(
                {
                    "full_attention": _ToyRope(100.0),
                    "sliding_attention": _ToyRope(1.0),
                }
            )
        return _ToyRope(10.0)


class _StackCarryHooks(StackHooks[Any, Any, Any]):
    """Stateless StackHooks carrying per-layer inputs via immutable tuple
    carry."""

    def before_stack(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext):
        return hidden_states, None, (hidden_states.mean(dim=-2),), None

    def on_layer_end(self, layer_idx, hidden_states, layer_out, static_meta, carry, stack_acc=None):
        return hidden_states, (*carry, hidden_states.mean(dim=-2))

    def extract_draft_context(self, hidden_states: Any, static_meta: Any, carry: Any, stack_acc: Any = None) -> Any:
        # 无状态提取：只读入参 carry 组装草稿上下文，不在 hooks 实例上缓存任何跨步列表
        return tuple(carry)


class _ToyDraftHead(DraftHead):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.seen_contexts: list[Any] = []
        self.grad_enabled_flags: list[bool] = []

    def iter_stages(self):
        return []

    def forward_draft(
        self,
        *,
        hidden_states: Any,
        seq_ctx: Any,
        loss_ctx: Any,
        draft_context: Any,
        embed_tokens: nn.Module,
        target_norm: nn.Module,
        lm_head: nn.Module,
        rotary_emb: nn.Module | None,
        position_embeddings: Any,
        aux_loss: Any = None,
        return_router_logits: bool = False,
    ) -> DraftHeadOutput:
        self.seen_contexts.append(draft_context)
        self.grad_enabled_flags.append(torch.is_grad_enabled())
        if isinstance(hidden_states, list):
            loss = sum(
                self.proj(h).square().mean() + self.proj(ctx[-1]).square().mean()
                for h, ctx in zip(hidden_states, draft_context)
            )
        else:
            loss = self.proj(hidden_states + draft_context[-1].unsqueeze(-2)).square().mean()
        return DraftHeadOutput(loss=loss)


class _DraftBackbone(_TinyBackbone):
    def __init__(self, config: TransformerConfig):
        super().__init__(config, rotary_kind="single", n_mtp_stages=0)
        self.stack_hooks = _StackCarryHooks()
        self._draft = _ToyDraftHead(config.hidden_size)

    def get_draft_head(self) -> DraftHead | None:
        return self._draft


class TestF2TiedIdentityAndLoopedPrefetch:
    """F2 绑权参数身份跨构建/物化/FSDP2 分片保持与循环调度预取安全测试。"""

    def test_tied_dense_and_moe_preserve_param_identity_across_build_meta_and_fully_shard(
        self, tmp_path: Path
    ) -> None:
        # 验证 Dense/MoE 绑权模型在 meta 构建、materialize_meta_preserving_ties 与 1-rank Gloo FSDP2 分片后均保持同一 Parameter 且可 save_hf
        attention = MHAConfig(
            num_attention_heads=2, num_key_value_heads=2, head_dim=16, qk_norm=True, sliding_window=None
        )
        dense_cfg = _dense_cfg(
            vocab_size=64,
            max_position_embeddings=128,
            eos_token_id=1,
            pad_token_id=0,
            num_hidden_layers=2,
            max_window_layers=2,
            hidden_size=32,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            attention=attention,
            tie_word_embeddings=True,
            compile_cfg=False,
        )
        moe_cfg = _tiny_moe_config()
        fsdp_cfg = FSDPConfig(
            torch_compile=False, param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, recompute_ratio=0.0
        )

        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/tied_pg", rank=0, world_size=1)
        try:
            for name, cfg in (("dense", dense_cfg), ("moe", moe_cfg)):
                with torch.device("meta"):
                    materialized = cfg.build()
                assert materialized.lm_head.weight is materialized.embed_tokens.weight
                materialize_meta_preserving_ties(materialized, torch.device("cpu"))
                assert materialized.lm_head.weight is materialized.embed_tokens.weight
                assert not materialized.embed_tokens.weight.is_meta
                materialized_report = materialized.save_hf(tmp_path / f"{name}_plain")
                assert materialized_report.weight_map
                assert (tmp_path / f"{name}_plain" / "config.json").is_file()

                with torch.device("meta"):
                    sharded = cfg.build()
                assert sharded.lm_head.weight is sharded.embed_tokens.weight
                sharded.fully_shard(fsdp_cfg, materialize_device="cpu")
                assert sharded.lm_head.weight is sharded.embed_tokens.weight
                assert not sharded.embed_tokens.weight.is_meta
                sharded_report = sharded.save_hf(tmp_path / f"{name}_fsdp")
                assert sharded_report.weight_map
                assert (tmp_path / f"{name}_fsdp" / "config.json").is_file()
        finally:
            dist.destroy_process_group()

    def test_tied_moe_fp32_lm_head_pins_both_embed_and_head(self, tmp_path: Path) -> None:
        # 验证绑权 MoE 在 fp32_lm_head=True 下同时将 embed_tokens 与 lm_head pin 为 FP32 计算单元
        fsdp_cfg = FSDPConfig(
            torch_compile=False,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            recompute_ratio=0.0,
            fp32_lm_head=True,
        )
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/fp32_pg", rank=0, world_size=1)
        try:
            with torch.device("meta"):
                model = _tiny_moe_config(mesh_prefix="fp32_pin").build()
            model.fully_shard(fsdp_cfg, materialize_device="cpu")
            assert model.precision.mp_policy(model.embed_tokens).param_dtype == torch.float32
            assert model.precision.mp_policy(model.lm_head).param_dtype == torch.float32
            assert model.precision.mp_policy(model.norm).param_dtype == torch.bfloat16
        finally:
            dist.destroy_process_group()

    def test_materialize_meta_preserving_ties_rebinds_nested_backbone(self) -> None:
        # 验证 materialize_meta_preserving_ties 遍历嵌套子主干，在 tie_head=True 时重绑其 lm_head 与 embed_tokens
        class _Child(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(tie_head=True)
                self.embed_tokens = nn.Embedding(8, 16)
                self.lm_head = nn.Linear(16, 8, bias=False)

        class _Root(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.language_model = _Child()

        with torch.device("meta"):
            root = _Root()
        assert root.language_model.lm_head.weight is not root.language_model.embed_tokens.weight
        materialize_meta_preserving_ties(root, torch.device("cpu"))
        assert root.language_model.lm_head.weight is root.language_model.embed_tokens.weight
        assert not root.language_model.embed_tokens.weight.is_meta

    def test_looped_schedule_skips_ambiguous_static_prefetch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证循环调度 ["0","1","2","1","2","3"] 中多后继层 "2" 不会被错连静态前向预取到 "3"，唯一相邻对仍正常连线
        class _LoopedHooks(StackHooks[Any, Any]):
            def layer_schedule(self, layer_keys: Any) -> list[str]:
                return ["0", "1", "2", "1", "2", "3"]

        class _LoopedBackbone(TransformerBackbone):
            def _build_stack_hooks(self) -> StackHooks[Any, Any]:
                return _LoopedHooks()

            def build_layers(self, config: Any) -> nn.ModuleDict:
                return nn.ModuleDict(
                    {str(i): nn.Linear(config.hidden_size, config.hidden_size, bias=False) for i in range(4)}
                )

        cfg = _dense_config(compile_cfg=False).model_copy(update={"num_hidden_layers": 4})
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/loop_pg", rank=0, world_size=1)
        try:
            model = _LoopedBackbone(cfg)
            edges: list[tuple[int, int]] = []
            layer_idx = {id(layer): int(key) for key, layer in model.layers.items()}
            orig_set = FSDPModule.set_modules_to_forward_prefetch

            def spy_set(self: Any, targets: Any) -> Any:
                edges.extend(
                    (layer_idx[id(self)], layer_idx[id(t)])
                    for t in targets
                    if id(self) in layer_idx and id(t) in layer_idx
                )
                return orig_set(self, targets)

            with monkeypatch.context() as m:
                m.setattr(FSDPModule, "set_modules_to_forward_prefetch", spy_set)
                model.fully_shard(
                    FSDPConfig(
                        torch_compile=False,
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.bfloat16,
                        recompute_ratio=0.0,
                    ),
                    materialize_device="cpu",
                )
            assert (2, 3) not in edges
            assert (1, 2) in edges
        finally:
            dist.destroy_process_group()

    def test_fp32_cast_preserves_tied_param_identity(self) -> None:
        # 验证 FSDP FP32 主权重转换按 id 去重，embed_tokens 与 lm_head 绑权在转换后仍是同一 Parameter
        model = _TinyModel()
        model.embed_tokens = nn.Embedding(16, 8).to(torch.bfloat16)
        model.lm_head = nn.Linear(8, 16, bias=False).to(torch.bfloat16)
        model.lm_head.weight = model.embed_tokens.weight
        assert model.embed_tokens.weight is model.lm_head.weight
        cast_trainable_params_to_fp32_preserving_ties(model)
        assert model.embed_tokens.weight is model.lm_head.weight
        assert model.embed_tokens.weight.dtype == torch.float32
        FSDPSharder.cast_trainable_params_to_fp32(model)
        assert model.embed_tokens.weight is model.lm_head.weight

    def test_replicate_other_params_dedups_tied_params(self, tmp_path: Path) -> None:
        # 验证 EP/ETP 非专家参数复制按 id 去重，绑定的 embed_tokens/lm_head 复制后仍共享同一 DTensor Parameter
        model = _TinyModel()
        model.embed_tokens = nn.Embedding(16, 8)
        model.lm_head = nn.Linear(8, 16, bias=False)
        model.lm_head.weight = model.embed_tokens.weight
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/replicate_pg", rank=0, world_size=1)
        try:
            mesh = init_device_mesh("cpu", (1,))
            topo = ParallelTopology(world_mesh=mesh, fsdp_mesh=mesh, ep_mesh=mesh, ep_size=1, is_moe=True)
            FSDPSharder.replicate_other_params(model, topo)
            assert isinstance(model.embed_tokens.weight, DTensor)
            assert model.embed_tokens.weight is model.lm_head.weight
        finally:
            dist.destroy_process_group()

    def test_looped_schedule_monotonic_step_and_unique_router_keys(self) -> None:
        # 验证 Looped 调度按单调 step_idx 传 offload 钩子且 detached router_logits 键按执行步去重（D2 不再输出跨层 router_weights）
        class _LoopedHooks(StackHooks[Any, Any]):
            def __init__(self) -> None:
                self.schedule = ["0", "1", "0", "1"]
                self.offload_steps: list[int] = []

            def layer_schedule(self, layer_keys: Any) -> list[str]:
                return self.schedule

            def offload_tensors_for_layer(
                self, layer_idx: int, hidden_states: torch.Tensor, carry: Any
            ) -> list[torch.Tensor]:
                self.offload_steps.append(layer_idx)
                return []

        class _RouterLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(16, 16, bias=False)

            def forward(
                self,
                hidden_states: torch.Tensor,
                *,
                seq_ctx: SequenceContext,
                position_embeddings: Any = None,
                static_meta: Any = None,
                carry: Any = None,
            ) -> LayerForwardOutput:
                out = self.lin(hidden_states)
                logits = out.reshape(-1, 4)
                weights = torch.softmax(logits, dim=-1)
                topk_ids = torch.argmax(logits, dim=-1, keepdim=True)
                return LayerForwardOutput(
                    hidden_states=out,
                    router_results={
                        "logits": logits,
                        "router_weights": weights,
                        "topk_weights": weights.gather(1, topk_ids),
                        "topk_ids": topk_ids,
                        "tokens_per_expert": torch.zeros(4),
                    },
                )

        class _LoopedBackbone(_TinyBackbone):
            def build_layers(self, config: TransformerConfig) -> nn.ModuleDict:
                return nn.ModuleDict({"0": _RouterLayer(), "1": _RouterLayer()})

        cfg = _dense_cfg(num_hidden_layers=2)
        model = _LoopedBackbone(cfg)
        hooks = _LoopedHooks()
        model.stack_hooks = hooks
        model.aux_loss = AuxLossConfig(n_routed_experts=4, num_experts_per_tok=1).build()
        model.moe_runtime = MoERuntime()

        ids = torch.randint(2, 30, (1, 4))
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")
        output: dict[str, Any] = {"router_logits": {}}
        model._decoder_stack(
            hidden_states=torch.randn(1, 4, 16),
            position_embeddings=None,
            seq_ctx=seq_ctx,
            output=output,
            keep_router=True,
            balancing_ctx=None,
            z_ctx=None,
            nonpad_indices=torch.arange(4, dtype=torch.long),
            non_pad_token=4,
            num_tokens_global=None,
            z_world_size=1,
            pos_cache={},
        )
        assert hooks.offload_steps == [0, 1, 2, 3]
        assert set(output["router_logits"]) == {"layer0", "layer1", "layer0_step2", "layer1_step3"}
        assert all(not t.requires_grad for t in output["router_logits"].values())

    def test_wire_prefetch_guards_looped_schedule_end(self) -> None:
        # 验证 Looped 调度末层仍回绕首层时跳过末层->草稿阶段静态预取，线性调度仍正常连线
        class _ScheduleHooks(StackHooks[Any, Any]):
            def __init__(self, schedule: list[str]) -> None:
                self.schedule = schedule

            def layer_schedule(self, layer_keys: Any) -> list[str]:
                return self.schedule

        def _record(schedule: list[str]) -> list[tuple[int, int]]:
            model = _TinyBackbone(_dense_cfg(num_hidden_layers=2))
            model.stack_hooks = _ScheduleHooks(schedule)
            edges: list[tuple[int, int]] = []
            draft = nn.Linear(16, 16)
            draft_idx = 99
            for key, layer in model.layers.items():
                setattr(
                    layer,
                    "set_modules_to_forward_prefetch",
                    lambda targets, k=int(key): edges.extend(
                        (k, draft_idx) if t is draft else (k, -1) for t in targets
                    ),
                )
            setattr(draft, "set_modules_to_forward_prefetch", lambda targets: None)
            main_group = FSDPBlockGroup(blocks=model.layers, schedule_keys=tuple(schedule))
            draft_group = FSDPBlockGroup(blocks=(draft,))
            plan = FSDPShardPlan(
                fsdp_config=FSDPConfig(),
                topology=ParallelTopology(world_mesh=None, fsdp_mesh=None),
                precision=model.precision,
                chain_groups_prefetch=True,
            )
            FSDPSharder._wire_group_prefetches(
                model,
                [
                    (main_group, list(model.layers.items())),
                    (draft_group, [("0", draft)]),
                ],
                plan,
            )
            return edges

        assert (1, 99) not in _record(["0", "1", "0", "1"])
        assert (1, 99) in _record(["0", "1"])


class TestFSDPTopologyAndSelectiveAC:
    """FSDPSharder/FSDPBlockGroup Selective AC、按层覆写、草稿阶段分片与循环安全预取。"""

    def test_selective_ac_policy_fn_fwd_bwd_parity_and_clean_state_dict(self):
        # 验证 apply_activation_checkpointing(policy_fn=...) 非重入 Selective AC 前反向数值一致且 state_dict 键干净
        class _SacBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(8, 8)

            def forward(self, x):
                return {"out": torch.tanh(torch.sin(self.lin(x))) * x}

        torch.manual_seed(0)
        ref = _SacBlock()
        sac_mod = _SacBlock()
        sac_mod.load_state_dict(ref.state_dict())

        def policy(ctx, op, *args, **kwargs):
            return (
                CheckpointPolicy.MUST_SAVE if op == torch.ops.aten.sin.default else CheckpointPolicy.PREFER_RECOMPUTE
            )

        wrapped = ckpt_utils.apply_activation_checkpointing(sac_mod, policy_fn=policy)
        assert isinstance(wrapped, type(ckpt_utils.apply_activation_checkpointing(nn.Linear(2, 2))))
        assert list(wrapped.state_dict().keys()) == ["lin.weight", "lin.bias"]
        for key in wrapped.state_dict():
            assert "_checkpoint_wrapped_module" not in key
            assert ckpt_utils.clean_checkpoint_fqn(key) == key

        x_ref = torch.randn(4, 8, requires_grad=True)
        x_sac = x_ref.detach().clone().requires_grad_(True)
        y_ref = ref(x_ref)["out"].sum()
        y_ref.backward()
        y_sac = wrapped(x_sac)["out"].sum()
        y_sac.backward()
        torch.testing.assert_close(y_ref, y_sac, rtol=0, atol=0)
        torch.testing.assert_close(x_ref.grad, x_sac.grad, rtol=1e-5, atol=1e-5)
        assert unwrap_checkpoint(wrapped) is sac_mod

    def test_should_recompute_skips_last_only_for_moe_or_draft(self) -> None:
        # 验证纯 Dense 无草稿 recompute_ratio=1.0 时末层仍重计算，而 MoE/带草稿阶段保持末层跳过 AC
        fsdp_cfg = FSDPConfig(recompute_ratio=1.0, torch_compile=False)
        dense = _TinyBackbone(_dense_cfg(num_hidden_layers=4))
        assert dense.fsdp_block_groups(fsdp_cfg)[0].recompute_block_indices == frozenset({0, 1, 2, 3})

        moe = _TinyBackbone(_dense_cfg(num_hidden_layers=4))
        moe._is_moe_arch = True
        assert moe.fsdp_block_groups(fsdp_cfg)[0].recompute_block_indices == frozenset({0, 1, 2})

        with_draft = _TinyBackbone(_dense_cfg(num_hidden_layers=4), n_mtp_stages=1)
        groups = with_draft.fsdp_block_groups(fsdp_cfg)
        assert groups[0].recompute_block_indices == frozenset({0, 1, 2, 3})
        assert groups[1].recompute_block_indices == frozenset()

    def test_recompute_last_layer_default_and_moe_groups(self) -> None:
        # 验证 FSDPConfig.recompute_last_layer 默认 False，MoE 下 False 跳末层（0..N-2）、True 包含末层（0..N-1）且末层 reshard 不变
        assert FSDPConfig().recompute_last_layer is False
        layers = nn.ModuleDict({str(i): nn.Linear(8, 8) for i in range(5)})
        for flag, expected in (
            (False, frozenset({0, 1, 2, 3})),
            (True, frozenset({0, 1, 2, 3, 4})),
        ):
            cfg = FSDPConfig(recompute_ratio=1.0, recompute_last_layer=flag, torch_compile=False)
            groups = build_backbone_block_groups(
                layers=layers,
                stages=(),
                draft_head=None,
                fsdp_config=cfg,
                is_moe=True,
                compile_ac=False,
                preserve_rng=True,
                schedule_keys=tuple(layers.keys()),
            )
            assert len(groups) == 1
            assert groups[0].recompute_block_indices == expected
            assert groups[0].last_block_reshard_after_forward is False

    def test_recompute_last_layer_draft_and_partial_budget_groups(self) -> None:
        # 验证草稿/MTP 下 False 跳过最后阶段、True 覆盖全部主干与草稿层，且 recompute_ratio=0.5 时不超过 num_recompute 预算
        layers = nn.ModuleDict({str(i): nn.Linear(8, 8) for i in range(4)})
        stages = (nn.Linear(8, 8), nn.Linear(8, 8))
        cfg_off = FSDPConfig(recompute_ratio=1.0, recompute_last_layer=False, torch_compile=False)
        cfg_on = FSDPConfig(recompute_ratio=1.0, recompute_last_layer=True, torch_compile=False)

        g_off = build_backbone_block_groups(
            layers=layers,
            stages=stages,
            draft_head=None,
            fsdp_config=cfg_off,
            is_moe=False,
            compile_ac=False,
            preserve_rng=True,
            schedule_keys=tuple(layers.keys()),
        )
        g_on = build_backbone_block_groups(
            layers=layers,
            stages=stages,
            draft_head=None,
            fsdp_config=cfg_on,
            is_moe=False,
            compile_ac=False,
            preserve_rng=True,
            schedule_keys=tuple(layers.keys()),
        )
        assert len(g_off) == 2 and len(g_on) == 2
        assert g_off[0].recompute_block_indices == frozenset({0, 1, 2, 3})
        assert g_off[1].recompute_block_indices == frozenset({0})
        assert g_on[0].recompute_block_indices == frozenset({0, 1, 2, 3})
        assert g_on[1].recompute_block_indices == frozenset({0, 1})
        assert g_on[0].last_block_reshard_after_forward is True
        assert g_on[1].last_block_reshard_after_forward is False

        # total_layers=4（MoE 无 stages）ratio=0.5 -> num_recompute=2，recompute_last_layer=True 也只选前 2 层
        part_moe = build_backbone_block_groups(
            layers=layers,
            stages=(),
            draft_head=None,
            fsdp_config=FSDPConfig(recompute_ratio=0.5, recompute_last_layer=True, torch_compile=False),
            is_moe=True,
            compile_ac=False,
            preserve_rng=True,
            schedule_keys=tuple(layers.keys()),
        )
        assert part_moe[0].recompute_block_indices == frozenset({0, 1})

        # total_layers=6（4 主干 + 2 草稿）ratio=0.5 -> num_recompute=3，True 仅前 3 个主干层入选、草稿阶段不超限
        part_stages = build_backbone_block_groups(
            layers=layers,
            stages=stages,
            draft_head=None,
            fsdp_config=FSDPConfig(recompute_ratio=0.5, recompute_last_layer=True, torch_compile=False),
            is_moe=True,
            compile_ac=False,
            preserve_rng=True,
            schedule_keys=tuple(layers.keys()),
        )
        assert part_stages[0].recompute_block_indices == frozenset({0, 1, 2})
        assert part_stages[1].recompute_block_indices == frozenset()

    def test_recompute_last_layer_checkpoint_wrapper_fwd_bwd_parity(self) -> None:
        # 验证经 build_backbone_block_groups + FSDPSharder.apply_activation_checkpointing 后末层/末阶段真实包 CheckpointWrapper，且 loss 与非零梯度一致

        class _TinyStack(nn.Module):
            def __init__(self, n_layers: int, n_stages: int, hidden: int = 16) -> None:
                super().__init__()
                self.layers = nn.ModuleDict(
                    {
                        str(i): nn.Sequential(nn.Linear(hidden, 32), nn.Tanh(), nn.Linear(32, hidden))
                        for i in range(n_layers)
                    }
                )
                self.stages = nn.ModuleList(
                    [nn.Sequential(nn.Linear(hidden, 32), nn.Tanh(), nn.Linear(32, hidden)) for _ in range(n_stages)]
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for blk in self.layers.values():
                    x = x + blk(x)
                for stg in self.stages:
                    x = x + stg(x)
                return x.square().mean()

        def _apply_groups(model: _TinyStack, fsdp_cfg: FSDPConfig, is_moe: bool) -> None:
            groups = build_backbone_block_groups(
                layers=model.layers,
                stages=tuple(model.stages),
                draft_head=None,
                fsdp_config=fsdp_cfg,
                is_moe=is_moe,
                compile_ac=False,
                preserve_rng=False,
                schedule_keys=tuple(model.layers.keys()),
            )
            main = groups[0]
            for pos, (key, layer) in enumerate(list(model.layers.items())):
                model.layers[key] = FSDPSharder.apply_activation_checkpointing(
                    layer,
                    should_recompute=pos in (main.recompute_block_indices or frozenset()),
                    preserve_rng_state=False,
                )
            if len(groups) > 1:
                stg_grp = groups[1]
                for pos, stg in enumerate(list(model.stages)):
                    model.stages[pos] = FSDPSharder.apply_activation_checkpointing(
                        stg,
                        should_recompute=pos in (stg_grp.recompute_block_indices or frozenset()),
                        preserve_rng_state=False,
                    )

        torch.manual_seed(123)
        base_sd_moe = _TinyStack(4, 0).state_dict()
        base_sd_stages = _TinyStack(4, 2).state_dict()
        torch.manual_seed(456)
        x_ref = torch.randn(3, 16)

        # MoE（无 stages）下末层 wrapper 存在性与 loss/grad 对账
        ref_moe = _TinyStack(4, 0)
        ref_moe.load_state_dict(base_sd_moe)
        ref_loss = ref_moe(x_ref.clone().requires_grad_(True))
        ref_loss.backward()
        assert all(p.grad is not None and p.grad.norm().item() > 0 for p in ref_moe.parameters())

        for flag, expected_last_wrapped in ((False, False), (True, True)):
            m = _TinyStack(4, 0)
            m.load_state_dict(base_sd_moe)
            _apply_groups(
                m,
                FSDPConfig(recompute_ratio=1.0, recompute_last_layer=flag, torch_compile=False),
                is_moe=True,
            )
            assert isinstance(m.layers["3"], CheckpointWrapper) is expected_last_wrapped
            loss = m(x_ref.clone().requires_grad_(True))
            loss.backward()
            torch.testing.assert_close(loss, ref_loss, atol=1e-6, rtol=1e-5)
            for p_ref, p in zip(ref_moe.parameters(), m.parameters(), strict=True):
                assert p.grad is not None and p_ref.grad is not None and p.grad.norm().item() > 0
                torch.testing.assert_close(p.grad, p_ref.grad, atol=1e-5, rtol=1e-4)

        # 带草稿 stages 下 False 只包 stage0、True 包 stage0+stage1，且前反向与参考一致
        ref_m = _TinyStack(4, 2)
        ref_m.load_state_dict(base_sd_stages)
        ref_loss = ref_m(x_ref.clone().requires_grad_(True))
        ref_loss.backward()
        assert all(p.grad is not None and p.grad.norm().item() > 0 for p in ref_m.parameters())

        for flag, expected_stage_wrapped in ((False, [True, False]), (True, [True, True])):
            m = _TinyStack(4, 2)
            m.load_state_dict(base_sd_stages)
            _apply_groups(
                m,
                FSDPConfig(recompute_ratio=1.0, recompute_last_layer=flag, torch_compile=False),
                is_moe=False,
            )
            assert [isinstance(s, CheckpointWrapper) for s in m.stages] == expected_stage_wrapped
            assert all(isinstance(blk, CheckpointWrapper) for blk in m.layers.values())
            loss = m(x_ref.clone().requires_grad_(True))
            loss.backward()
            torch.testing.assert_close(loss, ref_loss, atol=1e-6, rtol=1e-5)
            for p_ref, p in zip(ref_m.parameters(), m.parameters(), strict=True):
                assert p.grad is not None and p_ref.grad is not None and p.grad.norm().item() > 0
                torch.testing.assert_close(p.grad, p_ref.grad, atol=1e-5, rtol=1e-4)

    def test_recompute_last_layer_fully_shard_gloo_1rank(self) -> None:
        # 验证公开 fully_shard 路径在 1-rank Gloo CPU 上真实分片后末阶段（mtp[1]）AC 包装符合开关且 reshard 策略保持原契约
        for flag, expected_last_ac in ((False, False), (True, True)):
            with _gloo_1rank():
                model = _TinyBackbone(_dense_cfg(num_hidden_layers=4), n_mtp_stages=2)
                model.fully_shard(
                    FSDPConfig(
                        param_dtype=torch.float32,
                        reduce_dtype=torch.float32,
                        torch_compile=False,
                        recompute_ratio=1.0,
                        recompute_last_layer=flag,
                    ),
                    materialize_device="cpu",
                )
                mtp = model.mtp
                assert mtp is not None
                assert isinstance(mtp[0], CheckpointWrapper)
                assert isinstance(mtp[1], CheckpointWrapper) is expected_last_ac
                # recompute_last_layer 只影响 AC 范围：主干末层仍全量 AC 且 reshard_after_forward 始终为 True
                assert isinstance(model.layers["3"], CheckpointWrapper)
                last_pg = model.layers["3"]._get_fsdp_state()._fsdp_param_group
                assert last_pg._reshard_after_forward is True

    def test_layer_activation_checkpoint_override(self):
        # 验证 layer.activation_checkpoint_override 为 True/False/None 时分别强制开启、强制关闭、回退全局预算
        class _Layer(nn.Module):
            def __init__(self, override):
                super().__init__()
                self.activation_checkpoint_override = override
                self.lin = nn.Linear(4, 4)

            def forward(self, x):
                return self.lin(x)

        force_on = _Layer(True)
        force_off = _Layer(False)
        fallback = _Layer(None)
        assert ckpt_utils.is_checkpoint_replay() is False
        w_on = FSDPSharder.apply_activation_checkpointing(force_on, should_recompute=False)
        w_off = FSDPSharder.apply_activation_checkpointing(force_off, should_recompute=True)
        w_none_on = FSDPSharder.apply_activation_checkpointing(fallback, should_recompute=True)
        w_none_off = FSDPSharder.apply_activation_checkpointing(_Layer(None), should_recompute=False)
        assert isinstance(w_on, type(ckpt_utils.apply_activation_checkpointing(nn.Linear(2, 2))))
        assert w_off is force_off
        assert w_none_on is not fallback and unwrap_checkpoint(w_none_on) is fallback
        assert w_none_off.__class__ is _Layer

    def test_iter_draft_stages_sharding_budget_and_prefetch(self):
        # 验证并行 mtp 草稿阶段在统一 AC 预算、layers[-1] reshard_after_forward=True 与完整 prefetch 链下走真实 FSDP2
        with _gloo_1rank():
            model = _TinyBackbone(_dense_cfg(num_hidden_layers=4), n_mtp_stages=2)
            # 只测试分片拓扑，避免真实层在 meta/cpu 精度转换；on_weights_rematerialized 已就绪
            pref_calls: list[tuple[Any, list[Any]]] = []
            orig_set = FSDPModule.set_modules_to_forward_prefetch

            def spy_set(self, targets):
                pref_calls.append((self, list(targets)))
                return orig_set(self, targets)

            FSDPModule.set_modules_to_forward_prefetch = spy_set
            try:
                fsdp_cfg = FSDPConfig(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.float32,
                    recompute_ratio=0.5,
                    reshard_after_forward=False,
                )
                assert model.iter_draft_stages() == list(model.mtp)
                model.fully_shard(fsdp_cfg)
            finally:
                FSDPModule.set_modules_to_forward_prefetch = orig_set

            # 总阶段 6 层 (4 主干 + 2 草稿)，recompute_ratio=0.5 -> 前 3 个全局阶段走 AC
            wrapped_types = [
                isinstance(l, type(ckpt_utils.apply_activation_checkpointing(nn.Linear(2, 2))))
                for l in model.layers.values()
            ]
            assert wrapped_types == [True, True, True, False], f"AC budget mismatch: {wrapped_types}"
            # layers[-1] 在存在草稿阶段时强制 reshard_after_forward=True（尽管 fsdp_config 设为 False）
            assert model.layers["3"]._get_fsdp_state()._fsdp_param_group._reshard_after_forward is True

            layer_mods = {id(m): f"L{i}" for i, m in enumerate(model.layers.values())}
            for i, m in enumerate(model.mtp):
                layer_mods[id(m)] = f"D{i}"

            def label(m: Any) -> str:
                return layer_mods.get(id(m), type(m).__name__)

            edges = {(label(src), label(t)) for src, targets in pref_calls for t in targets}
            assert ("L3", "D0") in edges
            assert ("D0", "D1") in edges
            assert ("L2", "L3") in edges

    def test_cycle_safe_prefetch_skips_loop_back_edges(self):
        # 验证 StackHooks.layer_schedule 出现重复/循环键时不生成回边或重复物理层静态 prefetch
        model = _TinyBackbone(_dense_cfg(num_hidden_layers=3))

        class _LoopHooks(StackHooks[Any, Any]):
            def layer_schedule(self, layer_keys):
                return ["0", "1", "2", "0", "1", "2"]

        model.stack_hooks = _LoopHooks()
        edges: list[tuple[int, int]] = []
        idx_of = {id(layer): int(k) for k, layer in model.layers.items()}
        for layer in model.layers.values():
            layer.set_modules_to_forward_prefetch = lambda targets, idx=idx_of[id(layer)]: edges.extend(
                (idx, idx_of[id(t)]) for t in targets
            )
        main_group = FSDPBlockGroup(blocks=model.layers, schedule_keys=("0", "1", "2", "0", "1", "2"))
        plan = FSDPShardPlan(
            fsdp_config=FSDPConfig(),
            topology=ParallelTopology(world_mesh=None, fsdp_mesh=None),
            precision=model.precision,
        )
        FSDPSharder._wire_group_prefetches(model, [(main_group, list(model.layers.items()))], plan)
        assert all(nxt > cur for cur, nxt in edges), f"loop-back edges leaked into prefetch: {edges}"
        assert len(edges) == len(set(edges)), f"duplicate prefetch edges recorded: {edges}"

    def test_multi_branch_schedule_prefetch_no_overwrite(self):
        # 验证多分支调度 ["0", "1", "0", "2"] 下多后继节点 "0" 跳过静态前向预取，避免错连 0->1
        model = _TinyBackbone(_dense_cfg(num_hidden_layers=3))

        class _BranchHooks(StackHooks[Any, Any]):
            def layer_schedule(self, layer_keys):
                return ["0", "1", "0", "2"]

        model.stack_hooks = _BranchHooks()
        recorded: dict[int, list[Any]] = {}
        for key, layer in model.layers.items():
            layer.set_modules_to_forward_prefetch = lambda targets, k=key: recorded.__setitem__(int(k), list(targets))
        main_group = FSDPBlockGroup(blocks=model.layers, schedule_keys=("0", "1", "0", "2"))
        plan = FSDPShardPlan(
            fsdp_config=FSDPConfig(),
            topology=ParallelTopology(world_mesh=None, fsdp_mesh=None),
            precision=model.precision,
        )
        FSDPSharder._wire_group_prefetches(model, [(main_group, list(model.layers.items()))], plan)
        assert recorded == {}

    def test_custom_draft_stages_sharded_with_policy_fn(self, monkeypatch: pytest.MonkeyPatch):
        # 验证自定义 DraftHead.iter_stages() 返回的阶段在通用分支下完成 AC(policy_fn 透传)、FSDP 分片与 prefetch
        hidden = 16

        class _Draft:
            def __init__(self, stages: list[nn.Module]):
                self._stages = stages

            def iter_stages(self):
                return list(self._stages)

            def forward_draft(self, **kwargs: Any):
                return DraftHeadOutput()

        class _Backbone(_TinyBackbone):
            def __init__(self, cfg):
                super().__init__(cfg, n_mtp_stages=0)
                self.custom_draft_stages = nn.ModuleList([_PosLayer(hidden, 4), _PosLayer(hidden, 5)])
                self._draft_head = _Draft(list(self.custom_draft_stages))

            def get_draft_head(self):
                return self._draft_head

        with _gloo_1rank():
            model = _Backbone(_dense_cfg(num_hidden_layers=3))

            def sentinel_policy(*a, **kw):
                return None

            setattr(model, "activation_checkpoint_policy_fn", sentinel_policy)
            seen_policy_fns: list[Any] = []
            orig_ac = ckpt_utils.apply_activation_checkpointing

            def spy_ac(module, **kwargs):
                seen_policy_fns.append(kwargs.get("policy_fn"))
                return orig_ac(module, **kwargs)

            monkeypatch.setattr(ckpt_utils, "apply_activation_checkpointing", spy_ac)
            fsdp_cfg = FSDPConfig(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                recompute_ratio=0.8,
                reshard_after_forward=False,
            )
            model.fully_shard(fsdp_cfg)

            # 5 个总阶段 ratio=0.8 -> num_recompute=4；非末层 AC 且透传了 policy_fn
            assert any(isinstance(s, CheckpointWrapper) for s in model.custom_draft_stages), (
                f"custom stages must be AC wrapped: {[type(s).__name__ for s in model.custom_draft_stages]}"
            )
            assert sentinel_policy in seen_policy_fns
            for stage in model.custom_draft_stages:
                assert isinstance(stage, FSDPModule), f"custom stage not FSDP sharded: {type(stage).__name__}"

    def test_frozen_dense_mtp_excluded_from_active_draft_budget(self):
        # 验证 Dense 冻结推理用 mtp_block 不计入活跃草稿阶段、不膨胀主干 AC 预算、不强制末层 reshard=True，但仍被分片

        with _gloo_1rank():
            cfg = _dense_cfg(num_hidden_layers=4, mtp_config=MTPConfig(num_layers=2, frozen=True))
            model = Dense(cfg)
            assert len(model.mtp_block.layers) == 2
            assert model.iter_draft_stages() == []
            fsdp_cfg = FSDPConfig(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                recompute_ratio=0.25,
                reshard_after_forward=False,
            )
            model.fully_shard(fsdp_cfg)
            ac_flags = [isinstance(l, CheckpointWrapper) for l in model.layers.values()]
            assert ac_flags == [True, False, False, False], f"frozen mtp inflated AC budget: {ac_flags}"
            last_pg = model.layers["3"]._get_fsdp_state()._fsdp_param_group
            assert last_pg._reshard_after_forward is False
            assert isinstance(model.mtp_block, FSDPModule)

    def test_deepclass_zero_backpointers_block_group_cast_shuffle_and_ignored_fp32(self):
        # 验证四大深模块零反向指针，以及 FSDPBlockGroup cast_forward_inputs=False、shuffle_shard_order 与 ignored_params 跳过 FP32 强转
        from xtuner.v1.model.core.base import BaseModel, XTunerBaseModelConfig
        from xtuner.v1.model.core.precision import PrecisionPolicy
        from xtuner.v1.model.core.runtime_compile import ModuleCompiler

        class _VisionLikeModel(BaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig())
                self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False).to(torch.bfloat16) for _ in range(3)])
                self.ignored_bf16 = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
                self.sync_precision()

            def fsdp_ignored_params(self, module: nn.Module) -> set[nn.Parameter]:
                return {self.ignored_bf16}

            def fsdp_block_groups(self, fsdp_config: FSDPConfig):
                return (
                    FSDPBlockGroup(
                        blocks=self.blocks,
                        recompute_ratio=0.5,
                        cast_forward_inputs=False,
                        shuffle_shard_order=True,
                        reshard_after_forward=True,
                    ),
                )

        with _gloo_1rank():
            model = _VisionLikeModel()
            for helper in (model.precision, model._sharder, model._compiler):
                assert not hasattr(helper, "_model") and not hasattr(helper, "model")
            assert isinstance(model.precision, PrecisionPolicy)
            assert isinstance(model._sharder, FSDPSharder)
            assert isinstance(model._compiler, ModuleCompiler)

            fsdp_cfg = FSDPConfig(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            model.fully_shard(fsdp_cfg)
            assert model.topology is not None and not hasattr(model.topology, "_model")
            # ignored_params 不得被 cast_trainable_params_to_fp32 强转（保持原始 bf16，守护 Commit 3 Engram 不变量）
            assert model.ignored_bf16.dtype == torch.bfloat16
            # 非 ignored 训练参数转为 FP32 主权重，且每块均保持 cast_forward_inputs=False（保护 VLM FP32 RoPE）
            for blk in model.blocks:
                assert isinstance(blk, FSDPModule)
                pg = blk._get_fsdp_state()._fsdp_param_group
                assert pg.mp_policy.cast_forward_inputs is False
                raw = unwrap_checkpoint(blk)
                assert raw.weight.dtype == torch.float32
            assert isinstance(model.blocks[0], CheckpointWrapper)
            assert not isinstance(model.blocks[2], CheckpointWrapper)
            # 单跳 reduce_gradients 零报错执行
            model.scale_and_reduce_grad()

    def test_parallel_topology_divisibility_prefetch_filter_and_nested_base_model(self):
        # 验证 ParallelTopology.build 显式整除 ValueError、prefetch_chain 过滤 shard_each_block=False 以及 3 层嵌套 BaseModel 不重复分片
        from xtuner.v1.model.core.base import BaseModel, XTunerBaseModelConfig
        from xtuner.v1.model.core.compose import BaseComposeModel, TowerSpec

        # 1. ParallelTopology.build 整除与正整数校验
        with pytest.raises(ValueError, match="world_size must be positive"):
            ParallelTopology.build(world_size=0, device="cpu")
        with pytest.raises(ValueError, match="hsdp_sharding_size must be positive"):
            ParallelTopology.build(world_size=4, hsdp_sharding_size=0, device="cpu")
        with pytest.raises(ValueError, match="divisible by hsdp_sharding_size"):
            ParallelTopology.build(is_moe=False, world_size=6, hsdp_sharding_size=4, device="cpu")
        with pytest.raises(ValueError, match=r"divisible by ep_size \* expert_tp_size"):
            ParallelTopology.build(is_moe=True, ep_size=3, expert_tp_size=2, world_size=8, device="cpu")
        with pytest.raises(ValueError, match="experts_fsdp_size .* divisible by hsdp_sharding_size"):
            ParallelTopology.build(is_moe=True, ep_size=1, hsdp_sharding_size=3, world_size=4, device="cpu")

        # 2. BaseComposeModel.prefetch_chain 仅串接 shard_each_block=True 的块组，否则回退整塔
        class _UnshardedBlocksTower(BaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig())
                self.blocks = nn.ModuleList([nn.Linear(4, 4)])

            def fsdp_block_groups(self, fsdp_config: FSDPConfig):
                return (FSDPBlockGroup(blocks=self.blocks, shard_each_block=False, prefetch=True),)

        class _LangStub(BaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig())
                self.embed_tokens = nn.Embedding(8, 4)
                self.layers = nn.ModuleDict({"0": nn.Linear(4, 4)})

        class _ComposeStub(BaseComposeModel):
            def __init__(self) -> None:
                nn.Module.__init__(self)
                self.config = cast(Any, XTunerBaseModelConfig())
                self.fsdp_config = None
                self.language_model = _LangStub()
                self.vision_tower = _UnshardedBlocksTower()
                self.multi_modal_projector = None

            def named_towers(self):
                return (
                    TowerSpec("language_model", self.language_model, "model-language", is_language=True),
                    TowerSpec("vision_tower", self.vision_tower, "model-vision"),
                )

        compose = _ComposeStub()
        edges = compose.prefetch_chain()
        assert edges[0] == (compose.language_model.embed_tokens, [compose.vision_tower])
        assert edges[1] == (compose.vision_tower, [compose.language_model])

        # 3. 3 层嵌套非 Compose BaseModel 只对直接子 BaseModel 递归分片，孙子模块仅调用 1 次
        calls: list[str] = []

        class _NestedModel(BaseModel):
            def __init__(self, tag: str, child: nn.Module | None = None) -> None:
                super().__init__(XTunerBaseModelConfig())
                self.tag = tag
                self.lin = nn.Linear(4, 4, bias=False)
                if child is not None:
                    self.holder = nn.ModuleList([child])

            def fully_shard(self, fsdp_config: FSDPConfig, *, materialize_device=None):
                calls.append(self.tag)
                return super().fully_shard(fsdp_config, materialize_device=materialize_device)

        with _gloo_1rank():
            leaf = _NestedModel("leaf")
            mid = _NestedModel("mid", leaf)
            root = _NestedModel("root", mid)
            root.fully_shard(FSDPConfig(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
            assert calls == ["root", "mid", "leaf"]
