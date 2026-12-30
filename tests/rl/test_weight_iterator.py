"""WeightIterator 权重同步批次导出公开行为测试。

TestFrozenMTPWeightUpdate
    test_frozen_mtp_parameters_remain_in_native_batches  冻结 MTP 参数随主模型 HF bucket 一并导出
TestGenericComposeLayerWeightUpdate
    test_generic_compose_layer_batches_default_prefixes  通用 BaseComposeModel 塔由 LoadSpec 声明默认前缀时正常导出
    test_generic_compose_layer_batches_custom_hf_prefix  塔声明自定义 _hf_prefix 时按声明前缀导出且视觉与投影互不覆盖
TestGenericComposeFSDP2LayerWeightUpdate
    test_compose_fsdp2_layer_batches_unshard_all_towers  2-rank Gloo FSDP2 下逐层导出各塔完整形状与数值
    test_missing_load_spec_raises_key_error  缺失 LoadSpec 时逐层导出显式抛 KeyError
TestCustomLoadSpecLayerExport
    test_iter_layer_hf_batches_honors_custom_global_hf_keys  iter_layer_hf_batches 以 LoadSpec.global_hf_keys 为唯一真源导出
    test_iter_layer_hf_batches_missing_key_raises 已初始化后删除 LoadSpec 条目不触发重建并显式抛 KeyError
    test_empty_global_hf_keys_skips_empty_batches  空 HF 键条目与空批次不产出空 WeightUpdateBatch
TestComposeLanguageModelOnly
    test_language_model_only_exports_language_submodule      纯语言开关开启时只导出语言塔
    test_language_model_only_disabled_exports_all_submodules 开关关闭时按塔顺序导出全部子模块
    test_non_pytorch_backends_ignore_lmdeploy_language_model_only 非 pytorch 后端忽略纯语言开关
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.tensor import DTensor

from xtuner.v1.config import FSDPConfig
from xtuner.v1.float8 import Float8Config, ScalingGranularity
from xtuner.v1.float8.fsdp_utils import WeightWithDynamicTilewiseFloat8CastTensor
from xtuner.v1.float8.triton_kernels.per_block_quant_gemm import per_block_quant_torch
from xtuner.v1.model_core.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.model_core.compose import BaseComposeConfig, BaseComposeModel
from xtuner.v1.model_hf import (
    CheckpointIO,
    HFWeightAdapter,
    StandardHFWeightAdapter,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
)
from xtuner.v1.rl.weight_update.data import (
    RolloutBackend,
    RolloutWeightUpdateInfo,
    RolloutWeightUpdateTarget,
    WeightUpdateBatch,
)
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator
from xtuner.v1.utils import get_device
from xtuner.v1.utils import load_spec as load_spec_module
from xtuner.v1.utils.load_spec import LoadSpec, ShardDescriptor


class MixedDtypeModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(XTunerBaseModelConfig())
        bind_hf_checkpoint_io(self)
        self.bf16_weight = nn.Parameter(torch.ones(2, device=get_device(), dtype=torch.bfloat16))
        self.fp32_weight = nn.Parameter(torch.ones(2, device=get_device(), dtype=torch.float32))
        self.fp32_param_names = ("fp32_weight",)
        self._notify_weights_rematerialized()


class ExpertShardModel(BaseModel):
    def __init__(self, ep_group: dist.ProcessGroup, ep_rank: int) -> None:
        super().__init__(XTunerBaseModelConfig())
        bind_hf_checkpoint_io(self)
        self.experts = nn.Parameter(
            torch.arange(ep_rank * 4, (ep_rank + 1) * 4, device=get_device(), dtype=torch.bfloat16)
        )
        self.fsdp_config = cast(Any, SimpleNamespace(ep_size=2))
        self.ep_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: ep_group)
        cast(Any, self._require_checkpoint_io()).load_spec_mapping = {
            "experts": LoadSpec(
                name="experts",
                global_hf_keys=[f"expert_{index}" for index in range(8)],
                global_shape=(8,),
                fused_dim=0,
                shards=[ShardDescriptor(dim=0, group=ep_group)],
                local_shape=(4,),
            )
        }
        cast(Any, self._require_checkpoint_io())._load_spec_initialized = True


class DirectFloat8WeightModel(BaseModel):
    def __init__(self, master: torch.Tensor) -> None:
        super().__init__(
            XTunerBaseModelConfig(
                float8_cfg=Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE),
            )
        )
        bind_hf_checkpoint_io(self, adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()))
        layer = nn.Module()
        layer.weight = nn.Parameter(
            WeightWithDynamicTilewiseFloat8CastTensor(
                master,
                torch.float8_e4m3fn,
                cast(Any, tuple(master.shape)),
            )
        )
        self.layers = nn.ModuleDict({"0": layer})
        self.fsdp_config = cast(Any, SimpleNamespace(ep_size=1))
        self._notify_weights_rematerialized()


def _single_rank_rollout_info(
    *,
    backend: RolloutBackend,
    transport_type: str = "ipc",
    rollout_config: Any = None,
) -> RolloutWeightUpdateInfo:
    return RolloutWeightUpdateInfo(
        rollout_config=cast(Any, rollout_config if rollout_config is not None else SimpleNamespace()),
        weight_update_targets=(
            RolloutWeightUpdateTarget(
                endpoint_rank=0,
                update_ranks=(0,),
                inference_engine_ranks=(0,),
                server_url="http://rollout",
                lifecycle_state="active",
            ),
        ),
        train_rank=0,
        transport_type=cast(Any, transport_type),
        backend=backend,
    )


class FrozenMTPModel(MixedDtypeModel):
    def __init__(self) -> None:
        super().__init__()
        self.mtp_block = nn.Module()
        self.mtp_block.weight = nn.Parameter(
            torch.ones(2, device=get_device(), dtype=torch.bfloat16), requires_grad=False
        )
        self._notify_weights_rematerialized()


class TestFrozenMTPWeightUpdate:
    def test_frozen_mtp_parameters_remain_in_native_batches(self) -> None:
        model = FrozenMTPModel()
        iterator = WeightIterator(
            config=SimpleNamespace(update_weight_bucket_size_in_gb=1, model_cfg=None),
            engine=SimpleNamespace(model=model),
            rollout_info=_single_rank_rollout_info(backend="pytorch"),
            global_hf_keys_mapping_cache={},
        )

        batches = list(iterator.iter_hf_batches(final_update=True))
        state_dict = {name: tensor for batch in batches for name, tensor in batch.state_dict.items()}

        assert not model.mtp_block.weight.requires_grad
        assert set(state_dict) == {"bf16_weight", "fp32_weight", "mtp_block.weight"}
        assert batches[-1].finished


def test_hf_weight_update_batches_have_one_dtype() -> None:
    model = MixedDtypeModel()
    rollout_info = _single_rank_rollout_info(backend="pytorch")
    iterator = WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1, model_cfg=None),
        engine=SimpleNamespace(model=model),
        rollout_info=rollout_info,
        global_hf_keys_mapping_cache={},
    )

    batches = list(iterator.iter_hf_batches())

    assert all(len({tensor.dtype for tensor in batch.state_dict.values()}) == 1 for batch in batches)
    state_dict = {name: tensor for batch in batches for name, tensor in batch.state_dict.items()}
    assert set(state_dict) == {"bf16_weight", "fp32_weight"}
    assert state_dict["bf16_weight"].dtype == torch.bfloat16
    assert state_dict["fp32_weight"].dtype == torch.float32


def test_fp8_hf_weight_update_uses_bfloat16() -> None:
    model = MixedDtypeModel()
    model.config.float8_cfg = Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE)
    model.fsdp_config = cast(Any, SimpleNamespace(ep_size=1))
    rollout_info = _single_rank_rollout_info(backend="pytorch")
    iterator = WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1, model_cfg=None),
        engine=SimpleNamespace(model=model),
        rollout_info=rollout_info,
        global_hf_keys_mapping_cache={},
    )

    state_dict = {name: tensor for batch in iterator.iter_hf_batches() for name, tensor in batch.state_dict.items()}

    assert state_dict["bf16_weight"].dtype == torch.bfloat16
    assert state_dict["fp32_weight"].dtype == torch.float32


def test_direct_fp8_weight_update_quantizes_bfloat16() -> None:
    generator = torch.Generator().manual_seed(11)
    checkpoint = torch.randn(128, 128, generator=generator).to(torch.bfloat16)
    master = checkpoint.to(torch.float32) + torch.randn(128, 128, generator=generator) * 1e-3
    expected_data, expected_scale = per_block_quant_torch(master.to(torch.bfloat16))
    fp16_data, fp16_scale = per_block_quant_torch(master.to(torch.float16))
    assert not (torch.equal(fp16_data, expected_data) and torch.equal(fp16_scale, expected_scale))

    model = DirectFloat8WeightModel(master)
    rollout_info = _single_rank_rollout_info(backend="turbomind")
    iterator = WeightIterator(
        config=SimpleNamespace(model_cfg=model.config),
        engine=SimpleNamespace(model=model),
        rollout_info=rollout_info,
        global_hf_keys_mapping_cache={},
    )

    (batch,) = list(iterator.iter_layer_batches())

    assert torch.equal(batch.state_dict["model.layers.0.weight"], expected_data)
    assert torch.equal(batch.state_dict["model.layers.0.weight_scale_inv"], expected_scale)


@pytest.mark.parametrize(
    ("rollout_ep", "rollout_tp", "train_rank", "expected_indices"),
    [
        pytest.param(1, 2, 0, range(8), id="rollout-tp2-rank0"),
        pytest.param(1, 2, 1, range(8), id="rollout-tp2-rank1"),
        pytest.param(2, 1, 0, range(0, 4), id="rollout-ep2-rank0"),
        pytest.param(2, 1, 1, range(4, 8), id="rollout-ep2-rank1"),
        pytest.param(4, 1, 0, range(0, 2), id="rollout-ep4-rank0"),
        pytest.param(4, 1, 1, range(2, 4), id="rollout-ep4-rank1"),
        pytest.param(4, 1, 2, range(4, 6), id="rollout-ep4-rank2"),
        pytest.param(4, 1, 3, range(6, 8), id="rollout-ep4-rank3"),
    ],
)
def test_ipc_hf_weight_batches_follow_rollout_expert_topology(
    monkeypatch: pytest.MonkeyPatch,
    rollout_ep: int,
    rollout_tp: int,
    train_rank: int,
    expected_indices: range,
) -> None:
    ep_group = dist.ProcessGroup(dist.HashStore(), 0, 1)
    train_ep_rank = train_rank % 2
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2 if group is ep_group else 1)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: train_ep_rank if group is ep_group else train_rank)
    model = ExpertShardModel(ep_group, train_ep_rank)

    def gather_train_ep_shards(
        tensor_list: list[torch.Tensor],
        group: dist.ProcessGroup,
    ) -> list[list[torch.Tensor]]:
        assert group is ep_group
        return [
            [
                torch.arange(0, 4, device=tensor.device, dtype=tensor.dtype),
                torch.arange(4, 8, device=tensor.device, dtype=tensor.dtype),
            ]
            for tensor in tensor_list
        ]

    monkeypatch.setattr(load_spec_module, "foreach_all_gather", gather_train_ep_shards)
    rollout_info = RolloutWeightUpdateInfo(
        rollout_config=cast(
            Any,
            SimpleNamespace(
                expert_parallel_size=rollout_ep,
                tensor_parallel_size=rollout_tp,
            ),
        ),
        weight_update_targets=(
            RolloutWeightUpdateTarget(
                endpoint_rank=train_rank,
                update_ranks=tuple(range(max(rollout_ep, rollout_tp))),
                inference_engine_ranks=tuple(range(max(rollout_ep, rollout_tp))),
                server_url="http://rollout",
                lifecycle_state="active",
            ),
        ),
        train_rank=train_rank,
        transport_type="ipc",
        backend="pytorch",
    )
    iterator = WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1, model_cfg=None),
        engine=SimpleNamespace(model=model),
        rollout_info=rollout_info,
        global_hf_keys_mapping_cache={},
    )

    state_dict = {name: tensor for batch in iterator.iter_hf_batches() for name, tensor in batch.state_dict.items()}

    assert set(state_dict) == {f"expert_{index}" for index in expected_indices}
    for index in expected_indices:
        torch.testing.assert_close(
            state_dict[f"expert_{index}"].cpu(),
            torch.tensor([index], dtype=torch.bfloat16),
        )


class _TinySubmoduleConfig(XTunerBaseModelConfig):
    param_name: str

    def build(self) -> "_TinySubmoduleModel":
        return _TinySubmoduleModel(self)


class _TinySubmoduleModel(BaseModel):
    def __init__(self, config: _TinySubmoduleConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(self)
        setattr(self, config.param_name, nn.Parameter(torch.ones(2, device=get_device(), dtype=torch.bfloat16)))
        self._notify_weights_rematerialized()


def _tiny_compose_model() -> BaseComposeModel:
    model = BaseComposeModel(
        BaseComposeConfig(
            vision_config=_TinySubmoduleConfig(param_name="vision_patch"),
            projector_config=_TinySubmoduleConfig(param_name="projector_proj"),
            text_config=_TinySubmoduleConfig(param_name="language_proj"),
        )
    )
    # 冻结的 MTP 参数必须随 language_model 一起导出，不能按 requires_grad 过滤。
    model.language_model.mtp = nn.Module()
    model.language_model.mtp.weight = nn.Parameter(
        torch.ones(2, device=get_device(), dtype=torch.bfloat16), requires_grad=False
    )
    model.language_model._notify_weights_rematerialized()
    return model


def _compose_weight_iterator(
    model: BaseComposeModel,
    *,
    backend: RolloutBackend,
    transport_type: str = "ipc",
    rollout_config: Any = None,
) -> WeightIterator:
    return WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1, model_cfg=model.config),
        engine=SimpleNamespace(model=model),
        rollout_info=_single_rank_rollout_info(
            backend=backend,
            transport_type=transport_type,
            rollout_config=rollout_config,
        ),
        global_hf_keys_mapping_cache={},
    )


def _hf_keys(batches: list[WeightUpdateBatch]) -> set[str]:
    return {name for batch in batches for name in batch.state_dict}


def _assert_language_only_export(groups: list[list[WeightUpdateBatch]]) -> None:
    assert len(groups) == 1
    (batches,) = groups
    assert _hf_keys(batches) == {"language_proj", "mtp.weight"}
    # 结束空包恰好一个，位于语言组末尾。
    assert batches[-1].finished
    assert batches[-1].state_dict == {}
    assert all(not batch.finished for batch in batches[:-1])


def _assert_full_compose_export(groups: list[list[WeightUpdateBatch]], *, expect_final_marker: bool) -> None:
    assert [_hf_keys(group) for group in groups] == [
        {"language_proj", "mtp.weight"},
        {"vision_patch"},
        {"projector_proj"},
    ]
    batches = [batch for group in groups for batch in group]
    if expect_final_marker:
        # 仅最后一组的末尾有一个空结束包，其余批次都不是结束标记。
        assert batches[-1].finished
        assert batches[-1].state_dict == {}
        assert all(not batch.finished for batch in batches[:-1])
    else:
        assert all(not batch.finished for batch in batches)


class _LayerTextConfig(XTunerBaseModelConfig):
    hf_prefix: str = "model.language_model."

    def build(self) -> "_LayerTextModel":
        return _LayerTextModel(self)


class _LayerTextModel(BaseModel):
    config: _LayerTextConfig
    layers: nn.ModuleDict
    norm: nn.LayerNorm

    def __init__(self, config: _LayerTextConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(self, adapter=StandardHFWeightAdapter(prefix=config.hf_prefix, unprefixed_roots=()))
        self.layers = nn.ModuleDict({"0": nn.Linear(4, 4, bias=False)})
        self.norm = nn.LayerNorm(4)
        self._notify_weights_rematerialized()


class _PlainVisionConfig(XTunerBaseModelConfig):
    param_name: str
    fill: float = 1.0
    hf_prefix: str | None = None

    def build(self) -> "_PlainVisionModel":
        return _PlainVisionModel(self)


class _PlainVisionModel(BaseModel):
    def __init__(self, config: _PlainVisionConfig) -> None:
        super().__init__(config)
        prefix = config.hf_prefix if config.hf_prefix is not None else "model."
        if config.hf_prefix is not None:
            self._hf_prefix = config.hf_prefix
        bind_hf_checkpoint_io(self, adapter=StandardHFWeightAdapter(prefix=prefix, unprefixed_roots=()))
        param = nn.Parameter(torch.full((4, 4), config.fill))
        setattr(self, config.param_name, param)
        self._notify_weights_rematerialized()


class _GenericComposeModel(BaseComposeModel):
    """非 Qwen3VL 的通用多塔模型，用于验证 D13 去具体模型耦合。"""


class TestGenericComposeLayerWeightUpdate:
    """通用 BaseComposeModel 的 Turbomind 逐层权重导出行为。"""

    @staticmethod
    def _export(model: BaseComposeModel) -> dict[str, torch.Tensor]:
        bind_compose_checkpoint_io(model)
        iterator = WeightIterator(
            config=SimpleNamespace(model_cfg=model.config),
            engine=SimpleNamespace(model=model),
            rollout_info=_single_rank_rollout_info(backend="turbomind"),
            global_hf_keys_mapping_cache={},
        )
        return {k: v for batch in iterator.iter_layer_batches() for k, v in batch.state_dict.items()}

    def test_generic_compose_layer_batches_default_prefixes(self) -> None:
        # 塔配置声明模型真实默认前缀时按 LoadSpec.global_hf_keys 导出且视觉与投影不串键
        cfg = BaseComposeConfig(
            vision_config=_PlainVisionConfig(
                param_name="vision_w", fill=1.0, hf_prefix="model.vision_tower.", compile_cfg=False
            ),
            projector_config=_PlainVisionConfig(
                param_name="proj_w", fill=2.0, hf_prefix="model.multi_modal_projector.", compile_cfg=False
            ),
            text_config=_LayerTextConfig(compile_cfg=False),
            compile_cfg=False,
        )
        model = _GenericComposeModel(cfg)
        state_dict = self._export(model)

        assert "model.vision_tower.vision_w" in state_dict
        assert "model.multi_modal_projector.proj_w" in state_dict
        assert not any(k.startswith("model.visual.") for k in state_dict)
        assert state_dict["model.vision_tower.vision_w"].mean().item() == 1.0
        assert state_dict["model.multi_modal_projector.proj_w"].mean().item() == 2.0

    def test_generic_compose_layer_batches_custom_hf_prefix(self) -> None:
        # 塔声明 _hf_prefix="model.visual." 时视觉与投影分别加此前缀导出且参数值互不覆盖
        cfg = BaseComposeConfig(
            vision_config=_PlainVisionConfig(
                param_name="vision_w", fill=3.0, hf_prefix="model.visual.", compile_cfg=False
            ),
            projector_config=_PlainVisionConfig(
                param_name="proj_w", fill=4.0, hf_prefix="model.visual.", compile_cfg=False
            ),
            text_config=_LayerTextConfig(compile_cfg=False),
            compile_cfg=False,
        )
        model = _GenericComposeModel(cfg)
        state_dict = self._export(model)

        assert "model.language_model.layers.0.weight" in state_dict
        assert "model.language_model.norm.weight" in state_dict
        assert state_dict["model.visual.vision_w"].mean().item() == 3.0
        assert state_dict["model.visual.proj_w"].mean().item() == 4.0
        lang_model = cast(_LayerTextModel, model.language_model)
        torch.testing.assert_close(
            state_dict["model.language_model.layers.0.weight"],
            cast(nn.Linear, lang_model.layers["0"]).weight.detach().to(torch.bfloat16),
        )


def _compose_fsdp2_layer_export_worker(rank: int, store_path: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2)
    try:
        cfg = BaseComposeConfig(
            vision_config=_PlainVisionConfig(
                param_name="vision_w", fill=0.0, hf_prefix="model.vision_tower.", compile_cfg=False
            ),
            projector_config=_PlainVisionConfig(
                param_name="proj_w", fill=0.0, hf_prefix="model.multi_modal_projector.", compile_cfg=False
            ),
            text_config=_LayerTextConfig(compile_cfg=False),
            compile_cfg=False,
        )
        model = _GenericComposeModel(cfg)
        bind_compose_checkpoint_io(model)
        expected = {
            "model.language_model.layers.0.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4) * 0.25 + 1.0,
            "model.language_model.norm.weight": torch.arange(4, dtype=torch.float32) + 10.0,
            "model.language_model.norm.bias": torch.arange(4, dtype=torch.float32) + 20.0,
            "model.vision_tower.vision_w": torch.arange(16, dtype=torch.float32).reshape(4, 4) + 30.0,
            "model.multi_modal_projector.proj_w": torch.arange(16, dtype=torch.float32).reshape(4, 4) + 50.0,
        }
        with torch.no_grad():
            lang = cast(_LayerTextModel, model.language_model)
            cast(nn.Linear, lang.layers["0"]).weight.copy_(expected["model.language_model.layers.0.weight"])
            lang.norm.weight.copy_(expected["model.language_model.norm.weight"])
            lang.norm.bias.copy_(expected["model.language_model.norm.bias"])
            cast(Any, model.vision_tower).vision_w.copy_(expected["model.vision_tower.vision_w"])
            cast(Any, model.multi_modal_projector).proj_w.copy_(expected["model.multi_modal_projector.proj_w"])

        model.fully_shard(FSDPConfig(torch_compile=False))
        sharded_params = list(model.parameters())
        assert sharded_params and all(isinstance(param, DTensor) for param in sharded_params)
        assert all(
            cast(DTensor, param).to_local().numel() * dist.get_world_size() == param.numel()
            for param in sharded_params
        )
        iterator = WeightIterator(
            config=SimpleNamespace(model_cfg=model.config),
            engine=SimpleNamespace(model=model),
            rollout_info=_single_rank_rollout_info(backend="turbomind"),
            global_hf_keys_mapping_cache={},
        )
        state = {name: tensor for batch in iterator.iter_layer_batches() for name, tensor in batch.state_dict.items()}

        assert set(state) == set(expected)
        for name, expected_tensor in expected.items():
            assert state[name].shape == expected_tensor.shape, (name, state[name].shape, expected_tensor.shape)
            torch.testing.assert_close(state[name], expected_tensor.to(torch.bfloat16), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class TestGenericComposeFSDP2LayerWeightUpdate:
    """FSDP2 下通用 BaseComposeModel 的 Turbomind 逐层权重导出行为。"""

    def test_compose_fsdp2_layer_batches_unshard_all_towers(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        # 2-rank Gloo FSDP2 下 language_model/vision_tower/multi_modal_projector 均导出完整形状与精确数值
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        mp.spawn(_compose_fsdp2_layer_export_worker, args=(str(tmp_path / "gloo_store"),), nprocs=2, join=True)

    @pytest.mark.parametrize(
        ("tower_attr", "spec_key"),
        [
            pytest.param("vision_tower", "vision_w", id="vision_tower"),
            pytest.param("language_model", "layers.0.weight", id="language_layers"),
        ],
    )
    def test_missing_load_spec_raises_key_error(self, tower_attr: str, spec_key: str) -> None:
        # 任意塔参数缺失 LoadSpec 时显式抛 KeyError，不静默导出未分片/残片张量
        cfg = BaseComposeConfig(
            vision_config=_PlainVisionConfig(param_name="vision_w", fill=1.0, compile_cfg=False),
            projector_config=_PlainVisionConfig(param_name="proj_w", fill=2.0, compile_cfg=False),
            text_config=_LayerTextConfig(compile_cfg=False),
            compile_cfg=False,
        )
        model = _GenericComposeModel(cfg)
        bind_compose_checkpoint_io(model)
        owner = getattr(model, tower_attr)
        del owner._require_checkpoint_io().load_spec_mapping[spec_key]
        iterator = WeightIterator(
            config=SimpleNamespace(model_cfg=model.config),
            engine=SimpleNamespace(model=model),
            rollout_info=_single_rank_rollout_info(backend="turbomind"),
            global_hf_keys_mapping_cache={},
        )

        with pytest.raises(KeyError):
            list(iterator.iter_layer_batches())


class _InternVLLayerTextModel(_LayerTextModel):
    """用 InternVL 风格 language_model.model.* 真实 HF 键验证 LoadSpec 单真源。"""

    def __init__(self, config: _LayerTextConfig) -> None:
        super().__init__(config.model_copy(update={"hf_prefix": "language_model.model."}))


class _EmptyKeyAdapter(HFWeightAdapter):
    def to_hf_key_list(self, key: str) -> list[str]:
        return []

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        return loaded_tensor

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        return safetensor


class _EmptyKeyLayerModel(BaseModel):
    """仅含空 LoadSpec.global_hf_keys buffer 的模型，用于验证空批次过滤。"""

    def __init__(self) -> None:
        super().__init__(XTunerBaseModelConfig(compile_cfg=False))
        bind_hf_checkpoint_io(self, adapter=_EmptyKeyAdapter())
        layer = nn.Module()
        layer.register_buffer("cached", torch.zeros(2))
        self.layers = nn.ModuleDict({"0": layer})
        self._notify_weights_rematerialized()


class TestCustomLoadSpecLayerExport:
    """自定义 LoadSpec.global_hf_keys 的逐层导出与缺失条目 KeyError 行为。"""

    def test_iter_layer_hf_batches_honors_custom_global_hf_keys(self) -> None:
        # iter_layer_hf_batches 不再硬编码 model.layers./model.norm.，严格按 LoadSpec.global_hf_keys 导出
        model = _InternVLLayerTextModel(_LayerTextConfig(compile_cfg=False))
        cio = cast(CheckpointIO, model._require_checkpoint_io())
        batches = list(cio.iter_layer_hf_batches(save_dtype=torch.bfloat16))
        assert {name for batch in batches for name in batch} == {
            "language_model.model.layers.0.weight",
            "language_model.model.norm.weight",
            "language_model.model.norm.bias",
        }

    def test_iter_layer_hf_batches_missing_key_raises(self) -> None:
        # 已初始化后删除 LoadSpec 条目时不得重建映射，逐层导出显式抛 KeyError
        model = _InternVLLayerTextModel(_LayerTextConfig(compile_cfg=False))
        cio = cast(CheckpointIO, model._require_checkpoint_io())
        del cio.load_spec_mapping["norm.weight"]
        with pytest.raises(KeyError):
            list(cio.iter_layer_hf_batches(save_dtype=torch.bfloat16))

    def test_empty_global_hf_keys_skips_empty_batches(self) -> None:
        # 空 HF 键条目与空批次不产出空 WeightUpdateBatch
        model = _EmptyKeyLayerModel()
        cio = cast(CheckpointIO, model._require_checkpoint_io())
        assert list(cio.iter_layer_hf_batches(save_dtype=torch.bfloat16)) == []
        iterator = WeightIterator(
            config=SimpleNamespace(model_cfg=model.config),
            engine=SimpleNamespace(model=model),
            rollout_info=_single_rank_rollout_info(backend="turbomind"),
            global_hf_keys_mapping_cache={},
        )
        assert list(iterator.iter_layer_batches()) == []


class TestComposeLanguageModelOnly:
    """组合模型在 lmdeploy_language_model_only 开关下的子模块导出行为。"""

    @pytest.mark.parametrize("transport_type", ["ipc", "nccl"])
    def test_language_model_only_exports_language_submodule(self, transport_type: str) -> None:
        # 纯语言接收端只导出 language_model 权重（含冻结 MTP），且自带唯一结束包。
        model = _tiny_compose_model()
        iterator = _compose_weight_iterator(
            model,
            backend="pytorch",
            transport_type=transport_type,
            rollout_config=SimpleNamespace(extra_rollout_config={"lmdeploy_language_model_only": True}),
        )
        assert not cast(Any, model.language_model.mtp).weight.requires_grad

        groups = [list(group) for group in iterator.iter_batch_groups()]

        _assert_language_only_export(groups)

    @pytest.mark.parametrize(
        "rollout_config",
        [
            pytest.param(
                SimpleNamespace(extra_rollout_config={"lmdeploy_language_model_only": False}), id="explicit-false"
            ),
            pytest.param(SimpleNamespace(extra_rollout_config={}), id="missing-key"),
            pytest.param(SimpleNamespace(extra_rollout_config=None), id="none-dict"),
            pytest.param(SimpleNamespace(), id="missing-attribute"),
        ],
    )
    def test_language_model_only_disabled_exports_all_submodules(self, rollout_config: Any) -> None:
        # 开关关闭、缺省或 extra_rollout_config 为空时，三个子模块按原顺序导出。
        iterator = _compose_weight_iterator(_tiny_compose_model(), backend="pytorch", rollout_config=rollout_config)

        groups = [list(group) for group in iterator.iter_batch_groups()]

        _assert_full_compose_export(groups, expect_final_marker=True)

    @pytest.mark.parametrize("backend", ["vllm", "sglang"])
    def test_non_pytorch_backends_ignore_lmdeploy_language_model_only(self, backend: RolloutBackend) -> None:
        # 非 pytorch 后端不受该开关影响，仍导出全部子模块；结束包行为保持后端原样。
        iterator = _compose_weight_iterator(
            _tiny_compose_model(),
            backend=backend,
            rollout_config=SimpleNamespace(extra_rollout_config={"lmdeploy_language_model_only": True}),
        )

        groups = [list(group) for group in iterator.iter_batch_groups()]

        _assert_full_compose_export(groups, expect_final_marker=backend == "vllm")
