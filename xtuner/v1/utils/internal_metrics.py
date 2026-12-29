from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from mmengine.dist import get_world_size
from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator
from torch import nn
from torch.distributed.tensor import DTensor
from torch.utils.hooks import RemovableHandle
from typing_extensions import TypedDict

from xtuner.v1.module import LMHead, MHAConfig, MLAConfig, MultiHeadAttention, MultiLatentAttention
from xtuner.v1.module.attention.gated_deltanet import FusedRMSNormGated, has_fused_rms_norm_gated
from xtuner.v1.module_core.decoder_layer.contract import AttentionOutput, DecoderLayerContract
from xtuner.v1.utils.device import get_device
from xtuner.v1.utils.dtensor import cal_total_norm, group_tensors_by_device_mesh_and_placements


if TYPE_CHECKING:
    from xtuner.v1.model_core import BaseModel as XTunerBaseModel
    from xtuner.v1.model_core import ModelItem, MoEModelOutputs


DEVICE = get_device()


RMS_NORM_MONITOR_MODULES = (
    nn.Embedding,
    DecoderLayerContract,
    LMHead,
)

SMALL_VAL = -1e9

ATTENTION_CLS = (MultiHeadAttention, MultiLatentAttention)


class InternalMetrics(TypedDict, total=False):
    weight_rms: dict[str, float]
    weight_min: dict[str, float]
    weight_max: dict[str, float]
    maxvio: dict[str, float]
    drop_ratio: dict[str, float]
    router_logits_max: dict[str, float]
    router_logits_mean: dict[str, float]
    attn_max_lse: dict[str, float]
    attn_max_logits: dict[str, float]


internal_metrics_adapter = TypeAdapter(InternalMetrics)


class InternalMetricsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    internal_metrics_interval: int | None = None
    monitor_weights_rms_norm: bool = True
    monitor_attn_logits_stats: bool = True
    monitor_gdn_stats: bool | None = None  # only applies to models w/ GDN
    monitor_moe_router_logits_stats: bool | None = None  # only applies to MoE models
    monitor_moe_load_balance_stats: bool | None = None

    @model_validator(mode="after")
    def post_init(self):
        monitoring_fields = [
            self.monitor_weights_rms_norm,
            self.monitor_gdn_stats,
            self.monitor_attn_logits_stats,
            self.monitor_moe_router_logits_stats,
            self.monitor_moe_load_balance_stats,
        ]

        if all(field is False or field is None for field in monitoring_fields):
            self.internal_metrics_interval = None

        return self


class InternalMetricsRecorder:
    def __init__(self, internal_metrics_cfg: InternalMetricsConfig, model: XTunerBaseModel):
        self.internal_metrics_cfg = internal_metrics_cfg
        self.model: XTunerBaseModel = model.language_model if hasattr(model, "language_model") else model  # type: ignore[assignment]

        self.hooks: list[RemovableHandle] = []

        self._attn_monitor_type: str | None = None
        self.attn_max_lse: dict[str, torch.Tensor] = {}
        self.attn_max_logits: dict[str, torch.Tensor] = {}

        self.metrics = self._init_metrics_dict()
        self._closed = False

    def _init_metrics_dict(self) -> InternalMetrics:
        metrics: InternalMetrics = {}

        if self.internal_metrics_cfg.monitor_weights_rms_norm:
            metrics["weight_rms"] = {}

        if self.internal_metrics_cfg.monitor_gdn_stats:
            metrics["weight_min"] = {}
            metrics["weight_max"] = {}

        if self.internal_metrics_cfg.monitor_attn_logits_stats:
            attn_cfg: MHAConfig | MLAConfig = self.model.config.attention  # type: ignore[attr-defined]

            if isinstance(attn_cfg, MLAConfig):
                attn_impl = "flash_attention"
            else:
                attn_impl = attn_cfg.attn_impl

            if attn_impl == "eager_attention":
                # We typically won't use eager attn, but implement it here anyway
                self._attn_monitor_type = "attn_logits"
                metrics["attn_max_logits"] = {}
            elif not (DEVICE == "npu" and attn_impl == "flash_attention"):
                self._attn_monitor_type = "softmax_lse"
                metrics["attn_max_lse"] = {}

            for module in self.model.modules():
                if isinstance(module, ATTENTION_CLS):
                    if self._attn_monitor_type == "attn_logits":
                        self.attn_max_logits[module.name] = torch.tensor(SMALL_VAL).to(DEVICE)
                    elif self._attn_monitor_type == "softmax_lse":
                        self.attn_max_lse[module.name] = torch.tensor(SMALL_VAL).to(DEVICE)

        if getattr(self.model, "moe_runtime", None) is not None:
            if self.internal_metrics_cfg.monitor_moe_router_logits_stats:
                metrics["router_logits_max"] = {}
                metrics["router_logits_mean"] = {}

            if self.internal_metrics_cfg.monitor_moe_load_balance_stats:
                metrics["maxvio"] = {}
                metrics["drop_ratio"] = {}

        return metrics

    @torch.no_grad()
    def calculate_module_weight_rms(self, module: nn.Module, layer_name: str, dtype: torch.dtype = torch.float32):
        """Calculate the RMS of the module's parameters."""
        self._check_closed()

        if "weight_rms" not in self.metrics:
            return

        all_params = [param.data for param in module.parameters() if param.requires_grad]

        if not all_params:
            return

        grouped_params = group_tensors_by_device_mesh_and_placements(all_params)  # type: ignore[arg-type]

        total_norms = []
        total_numel = 0

        for params in grouped_params.values():
            total_norm = cal_total_norm(params, norm_type=2.0, foreach=True, dtype=dtype)
            total_norms.append(total_norm)
            total_numel += sum(p.numel() for p in params)

        param_l2_norm = torch.linalg.vector_norm(torch.stack(total_norms), ord=2.0, dtype=dtype)
        param_rms = param_l2_norm / total_numel**0.5

        self.metrics["weight_rms"][layer_name] = param_rms.item()

    @torch.no_grad()
    def calculate_module_weight_min_max(self, module_or_param: nn.Module | torch.Tensor, layer_name: str):
        """Calculate the min and max of the module's parameters."""
        self._check_closed()

        if "weight_min" not in self.metrics or "weight_max" not in self.metrics:
            return

        if isinstance(module_or_param, nn.Module):
            all_params = [param.data for param in module_or_param.parameters() if param.requires_grad]
        elif isinstance(module_or_param, torch.Tensor):
            if module_or_param.requires_grad:
                all_params = [module_or_param.data]
            else:
                all_params = []
        else:
            raise TypeError(f"module_or_param must be nn.Module or torch.Tensor, got {type(module_or_param)}")

        if not all_params:
            return

        local_params = []
        for param in all_params:
            if isinstance(param, DTensor):
                local_params.append(param.to_local())
            else:
                local_params.append(param)

        local_min = torch.min(torch.stack([p.min() for p in local_params]))
        local_max = torch.max(torch.stack([p.max() for p in local_params]))

        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(local_min, op=dist.ReduceOp.MIN)
            dist.all_reduce(local_max, op=dist.ReduceOp.MAX)

        self.metrics["weight_min"][layer_name] = local_min.item()
        self.metrics["weight_max"][layer_name] = local_max.item()

    def register_attn_output_hook(self, module: nn.Module):
        """Register attention output hook as a forward hook."""
        self._check_closed()

        def hook(module, input, output):
            if isinstance(output, AttentionOutput):
                softmax_lse, attn_logits = output.softmax_lse, output.attn_logits
            else:
                softmax_lse, attn_logits = output.get("softmax_lse"), output.get("attn_logits")
            if softmax_lse is not None:
                self.attn_max_lse[module.name] = torch.max(self.attn_max_lse[module.name], softmax_lse.max())

            if attn_logits is not None:
                self.attn_max_logits[module.name] = max(self.attn_max_logits[module.name], attn_logits.max())

        hook_handle: RemovableHandle = module.register_forward_hook(hook)
        self.hooks.append(hook_handle)

    @torch.no_grad()
    def pop_metrics(self, data_batches: list[ModelItem]):
        """Run a dummy forward to get metrics."""
        self._check_closed()

        for name, module in self.model.named_modules():
            if self.internal_metrics_cfg.monitor_attn_logits_stats and isinstance(module, ATTENTION_CLS):
                self.register_attn_output_hook(module)

            if self.internal_metrics_cfg.monitor_weights_rms_norm and isinstance(module, RMS_NORM_MONITOR_MODULES):
                self.calculate_module_weight_rms(module, self._clean_module_name(name), dtype=torch.float32)

            if (
                self.internal_metrics_cfg.monitor_gdn_stats
                and has_fused_rms_norm_gated
                and isinstance(module, FusedRMSNormGated)
            ):
                self.calculate_module_weight_min_max(module, self._clean_module_name(name))

            if self.internal_metrics_cfg.monitor_gdn_stats and hasattr(module, "A_log"):
                self.calculate_module_weight_min_max(module.A_log, f"{self._clean_module_name(name)}.A_log")

        additional_kwargs = {}
        if (
            self.internal_metrics_cfg.monitor_moe_router_logits_stats
            and getattr(self.model, "moe_runtime", None) is not None
        ):
            # for MoE model, add additional kwargs to return necessary stats
            additional_kwargs["return_router_logits"] = True

        # metrics before aggregation
        tokens_per_expert_global = None
        router_logits_max = defaultdict(list)
        router_logits_mean = defaultdict(list)

        # do dummy forward to get metrics
        if self.need_dummy_forward:
            for i in range(0, len(data_batches)):
                data_batch = data_batches[i]
                seq_ctx = data_batch["seq_ctx"]
                loss_ctx = data_batch["loss_ctx"]

                output = cast("MoEModelOutputs", self.model(seq_ctx=seq_ctx, loss_ctx=loss_ctx, **additional_kwargs))

                if (
                    self.internal_metrics_cfg.monitor_moe_load_balance_stats
                    and (cur_tokens_per_expert := getattr(output, "tokens_per_expert_global", None)) is not None
                ):
                    # At this point, tokens_per_expert_global is already all-reduced into current rank.
                    # [num_layers, num_experts]
                    if tokens_per_expert_global is None:
                        tokens_per_expert_global = cur_tokens_per_expert.float()
                    else:
                        tokens_per_expert_global += cur_tokens_per_expert.float()

                if (
                    self.internal_metrics_cfg.monitor_moe_router_logits_stats
                    and (cur_router_logits := getattr(output, "router_logits", None)) is not None
                ):
                    for layer_name, router_logits in cur_router_logits.items():
                        # [bsz, packed_len, num_experts]
                        router_logits_max[layer_name].append(router_logits.max())
                        router_logits_mean[layer_name].append(router_logits.mean())

        if tokens_per_expert_global is not None:
            avg_count_load = tokens_per_expert_global.mean(1)
            max_load_i = torch.amax(tokens_per_expert_global, dim=1)

            maxvio_all_layers = (max_load_i - avg_count_load) / avg_count_load

            centered_tokens_per_expert = tokens_per_expert_global - avg_count_load[:, None]
            drop_ratio_all_layers = (centered_tokens_per_expert).abs().mean(dim=1) / avg_count_load

            if "drop_ratio" in self.metrics:
                self.metrics["drop_ratio"].update(
                    {f"layer{idx}": drop_ratio_all_layers[idx].item() for idx in range(drop_ratio_all_layers.shape[0])}
                )
                drop_ratio = drop_ratio_all_layers.mean()
                self.metrics["drop_ratio"]["total"] = drop_ratio.item()

            if "maxvio" in self.metrics:
                self.metrics["maxvio"].update(
                    {f"layer{idx}": maxvio_all_layers[idx].item() for idx in range(max_load_i.shape[0])}
                )
                maxvio = maxvio_all_layers.mean()
                self.metrics["maxvio"]["total"] = maxvio.item()

        if "router_logits_max" in self.metrics and router_logits_max:
            for layer_name, router_logits_list in router_logits_max.items():
                # [bsz/intra_layer_micro_batch, ]
                local_router_logits_max = torch.max(torch.stack(router_logits_list))
                dist.all_reduce(local_router_logits_max, op=dist.ReduceOp.MAX)

                self.metrics["router_logits_max"][layer_name] = local_router_logits_max.item()

        if "router_logits_mean" in self.metrics and router_logits_mean:
            for layer_name, router_logits_list in router_logits_mean.items():
                # [bsz/intra_layer_micro_batch, ]
                local_router_logits_mean = torch.mean(torch.stack(router_logits_list))
                dist.all_reduce(local_router_logits_mean.div_(get_world_size()), op=dist.ReduceOp.SUM)

                self.metrics["router_logits_mean"][layer_name] = local_router_logits_mean.item()

        if "attn_max_lse" in self.metrics and self._attn_monitor_type == "softmax_lse":
            for layer_name, local_attn_max_lse in self.attn_max_lse.items():
                dist.all_reduce(local_attn_max_lse, op=dist.ReduceOp.MAX)

                self.metrics["attn_max_lse"][layer_name] = local_attn_max_lse.item()

        if "attn_max_logits" in self.metrics and self._attn_monitor_type == "attn_logits":
            for layer_name, local_attn_max_logits in self.attn_max_logits.items():
                dist.all_reduce(local_attn_max_logits, op=dist.ReduceOp.MAX)

                self.metrics["attn_max_logits"][layer_name] = local_attn_max_logits.item()

        self._maybe_reset_attn_max_lse_or_logits(self.attn_max_lse)
        self._maybe_reset_attn_max_lse_or_logits(self.attn_max_logits)

        for hook in self.hooks:
            hook.remove()

        return internal_metrics_adapter.validate_python(self.metrics)

    def close(self):
        if not self._closed:
            del self.metrics
            del self.attn_max_lse
            del self.attn_max_logits
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _check_closed(self):
        if self._closed:
            raise RuntimeError("`InternalMetricsRecorder` is closed and cannot be used")

    def __del__(self):
        self.close()

    def _maybe_reset_attn_max_lse_or_logits(self, target: dict[str, torch.Tensor]):
        if not target:
            return

        for v in target.values():
            if isinstance(v, torch.Tensor):
                v.fill_(SMALL_VAL)
            else:
                raise TypeError("Only Tensor type is allowed!")

    def _clean_module_name(self, name: str) -> str:
        if "._checkpoint_wrapped_module" in name:
            name = name.replace("._checkpoint_wrapped_module", "")
        if "._orig_mod" in name:
            name = name.replace("._orig_mod", "")
        return name

    @property
    def need_dummy_forward(self) -> bool:
        internal_metrics_cfg = self.internal_metrics_cfg
        if (
            internal_metrics_cfg.monitor_attn_logits_stats
            or internal_metrics_cfg.monitor_moe_router_logits_stats
            or internal_metrics_cfg.monitor_moe_load_balance_stats
        ):
            return True
        else:
            return False


def flatten_internal_metrics_for_logs(metrics: InternalMetrics, sep: str = "/") -> dict:
    internal_metrics_adapter.validate_python(metrics)

    items = []
    for name, sub_metrics in metrics.items():
        sub_metrics = cast(dict, sub_metrics)
        for k, v in sub_metrics.items():
            items.append((f"{name}{sep}{k}", v))

    return dict(items)
