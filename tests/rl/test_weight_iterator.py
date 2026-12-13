from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
from torch import nn

from xtuner.v1.float8 import Float8Config, ScalingGranularity
from xtuner.v1.float8.fsdp_utils import WeightWithDynamicTilewiseFloat8CastTensor
from xtuner.v1.float8.triton_kernels.per_block_quant_gemm import per_block_quant_torch
from xtuner.v1.model.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.model.compose.base import BaseComposeConfig, BaseComposeModel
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
        self.bf16_weight = nn.Parameter(torch.ones(2, device=get_device(), dtype=torch.bfloat16))
        self.fp32_weight = nn.Parameter(torch.ones(2, device=get_device(), dtype=torch.float32))
        self.fp32_param_names = ("fp32_weight",)
        self._init_load_spec()

    def to_hf_key_list(self, key: str) -> list[str]:
        return [key]

    def _model_hf_keys(self, key: str) -> list[str]:
        return [key]


class ExpertShardModel(BaseModel):
    def __init__(self, ep_group: dist.ProcessGroup, ep_rank: int) -> None:
        super().__init__(XTunerBaseModelConfig())
        self.experts = nn.Parameter(
            torch.arange(ep_rank * 4, (ep_rank + 1) * 4, device=get_device(), dtype=torch.bfloat16)
        )
        self.fsdp_config = SimpleNamespace(ep_size=2)
        self.ep_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: ep_group)
        self.load_spec_mapping = {
            "experts": LoadSpec(
                name="experts",
                global_hf_keys=[f"expert_{index}" for index in range(8)],
                global_shape=(8,),
                fused_dim=0,
                shards=[ShardDescriptor(dim=0, group=ep_group)],
                local_shape=(4,),
            )
        }

    def to_hf_key_list(self, key: str) -> list[str]:
        return [f"expert_{index}" for index in range(8)]


class DirectFloat8WeightModel(BaseModel):
    def __init__(self, master: torch.Tensor) -> None:
        super().__init__(
            XTunerBaseModelConfig(
                float8_cfg=Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE),
            )
        )
        layer = nn.Module()
        layer.weight = nn.Parameter(
            WeightWithDynamicTilewiseFloat8CastTensor(
                master,
                torch.float8_e4m3fn,
                tuple(master.shape),
            )
        )
        self.layers = nn.ModuleDict({"0": layer})
        self.fsdp_config = SimpleNamespace(ep_size=1)
        self._init_load_spec()

    def to_hf_key_list(self, key: str) -> list[str]:
        return [key]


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
        self._init_load_spec()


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
    model.fsdp_config = SimpleNamespace(ep_size=1)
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
        setattr(self, config.param_name, nn.Parameter(torch.ones(2, device=get_device(), dtype=torch.bfloat16)))
        self._init_load_spec()

    def to_hf_key_list(self, key: str) -> list[str]:
        return [key]

    def _model_hf_keys(self, key: str) -> list[str]:
        return [key]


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
    model.language_model._init_load_spec()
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
        assert not model.language_model.mtp.weight.requires_grad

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
