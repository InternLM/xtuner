"""Model output containers and batch-forward TypedDicts for ``model.core``."""

import importlib
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict
from torch.utils import _pytree
from typing_extensions import TypedDict

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import BalancingLossContext, BaseLossContext, ZLossContext
from xtuner.v1.module.decoder_layer.draft_head import DraftHeadOutput
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo


__all__ = [
    "BatchForwardInfo",
    "DataBatchInfo",
    "MoEBatchForwardInfo",
    "MoELossContextDict",
    "MoEModelOutputs",
    "ModelItem",
    "ModelOutputs",
    "assemble_backbone_outputs",
    "merge_draft_output",
]


class DataBatchInfo(TypedDict):
    step_consumed_tokens: int
    step_seqlen_tokens: int
    step_consumed_img_tokens: float
    efficient_attn_ratio: float
    img_efficient_attn_ratio: float


class BatchForwardInfo(TypedDict):
    logs_info: dict[str, float]
    extra_info: ModelForwardExtraLogInfo


class ModelOutputs(PydanticBaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    hidden_states: list[torch.Tensor] | None = None
    logits: torch.Tensor | None = None
    loss: torch.Tensor | None = None  # TODO: `forward_only` mode for RL
    extra_info: ModelForwardExtraLogInfo | dict | None = None  # TODO: `forward_only` mode for RL

    def free_nongrad_feature(self):
        """Release large intermediate tensors not needed for backward or
        logging.

        This method is called immediately after forward() in the micro-batch loop.
        It releases large tensors (logits, hidden_states) while keeping:
        - loss: needed for backward pass
        - extra_info: lightweight logging info needed by post_micro_batch_forward()
        """
        self.hidden_states = None
        self.logits = None

    # TODO: Only for avoid BC. Should be removed later.
    def __getitem__(self, key):
        return getattr(self, key)

    # TODO: Only for avoid BC. Should be removed later.
    def __contains__(self, key):
        return key in self.model_fields_set

    @classmethod
    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Automatically register every subclass as a pytree node so that
        # FSDP can traverse the output tensors and insert pre_backward_hooks.
        super().__init_subclass__(**kwargs)
        cls._register_pytree_node()

    @staticmethod
    def _model_field_names(model_type: type[PydanticBaseModel]) -> list[str]:
        return list(model_type.model_fields)

    @staticmethod
    def _flatten_pydantic_model(
        model: PydanticBaseModel,
    ) -> tuple[list[Any], tuple[type[PydanticBaseModel], list[str]]]:
        # Flatten the model into a list of field values (the "leaves") plus a
        # context tuple that carries enough information to reconstruct it.
        field_names = ModelOutputs._model_field_names(type(model))
        children = [getattr(model, field_name) for field_name in field_names]
        return children, (type(model), field_names)

    @staticmethod
    def _unflatten_pydantic_model(
        children: Iterable[Any],
        context: tuple[type[PydanticBaseModel], list[str]],
    ) -> PydanticBaseModel:
        # Reconstruct the model from the (possibly transformed) leaf values.
        # model_construct is used to bypass Pydantic validation, which is safe
        # here because the values were produced by the flatten step above.
        model_type, field_names = context
        values = dict(zip(field_names, children, strict=True))
        return model_type.model_construct(**values)

    @staticmethod
    def _flatten_pydantic_model_with_keys(
        model: PydanticBaseModel,
    ) -> tuple[list[tuple[_pytree.KeyEntry, Any]], tuple[type[PydanticBaseModel], list[str]]]:
        # Same as _flatten_pydantic_model but pairs each leaf with a KeyEntry
        # so that pytree-aware tools (e.g. torch.export) can emit human-readable
        # paths like "logits" instead of bare integer indices.
        field_names = ModelOutputs._model_field_names(type(model))
        key_children: list[tuple[_pytree.KeyEntry, Any]] = [
            (_pytree.GetAttrKey(field_name), getattr(model, field_name)) for field_name in field_names
        ]
        return key_children, (type(model), field_names)

    @staticmethod
    def _to_dumpable_context(context: tuple[type[PydanticBaseModel], list[str]]) -> dict[str, Any]:
        # Serialize the context to a JSON-compatible dict so that the pytree
        # structure can be saved (e.g. for torch.export / torch.compile cache).
        model_type, field_names = context
        return {
            "module": model_type.__module__,
            "qualname": model_type.__qualname__,
            "field_names": field_names,
        }

    @staticmethod
    def _from_dumpable_context(context: dict[str, Any]) -> tuple[type[PydanticBaseModel], list[str]]:
        # Deserialize the context produced by _to_dumpable_context by
        # dynamically importing the model class from its module + qualname.
        module = importlib.import_module(context["module"])
        model_type: Any = module
        for attr in context["qualname"].split("."):
            model_type = getattr(model_type, attr)
        return model_type, list(context["field_names"])

    @classmethod
    def _register_pytree_node(cls) -> None:
        # Guard against double-registration (e.g. when the module is reloaded).
        if cls in _pytree.SUPPORTED_NODES:
            return

        _pytree.register_pytree_node(
            cls,
            cls._flatten_pydantic_model,
            cls._unflatten_pydantic_model,
            serialized_type_name=f"{cls.__module__}.{cls.__qualname__}",
            to_dumpable_context=cls._to_dumpable_context,
            from_dumpable_context=cls._from_dumpable_context,
            flatten_with_keys_fn=cls._flatten_pydantic_model_with_keys,
        )


# Register the base class itself; subclasses are handled by __init_subclass__.
ModelOutputs._register_pytree_node()


class MoEModelOutputs(ModelOutputs):
    router_logits: dict[str, torch.Tensor] | None = None
    balancing_loss: torch.Tensor | None = None
    z_loss: torch.Tensor | None = None
    tokens_per_expert_global: torch.Tensor | None = None
    tokens_per_expert_by_spec: dict[tuple[int, int], torch.Tensor] | None = None
    mtp_loss: torch.Tensor | None = None

    def free_nongrad_feature(self):
        """Release large intermediate tensors not needed for backward or
        logging.

        This method is called immediately after forward() in the micro-batch loop.
        It releases large tensors (logits, hidden_states) while keeping:
        - loss: needed for backward pass
        - extra_info: lightweight logging info needed by post_micro_batch_forward()
        """
        super().free_nongrad_feature()
        self.router_logits = None


class MoEBatchForwardInfo(BatchForwardInfo):
    step_balancing_loss: float
    z_loss: float
    tokens_per_expert_global: int
    maxvio: float


class MoELossContextDict(TypedDict):
    lm: BaseLossContext
    balancing: BalancingLossContext | None
    z_loss: ZLossContext | None
    mtp: list[BaseLossContext] | None
    mtp_e2e_tv: BaseLossContext | None


class ModelItem(TypedDict):
    seq_ctx: SequenceContext
    loss_ctx: dict[str, BaseLossContext] | None


def merge_draft_output(output: dict[str, Any], draft_out: DraftHeadOutput, *, is_moe: bool) -> None:
    """Merge a draft head's loss/router/log fields into the backbone output
    dict."""
    if draft_out.loss is not None:
        if is_moe:
            output["mtp_loss"] = draft_out.loss
        else:
            output["loss"] = draft_out.loss if output.get("loss") is None else output["loss"] + draft_out.loss
    if draft_out.extra_losses:
        extra_sum = sum(draft_out.extra_losses.values())
        output["loss"] = extra_sum if output.get("loss") is None else output["loss"] + extra_sum

    info_updates: dict[str, Any] = {**(draft_out.extra_losses or {}), **(draft_out.extra_log_info or {})}
    if draft_out.router_logits:
        if is_moe or "router_logits" in output:
            output["router_logits"] = {**(output.get("router_logits") or {}), **draft_out.router_logits}
        else:
            info_updates["router_logits"] = draft_out.router_logits
    if info_updates:
        prev = output.get("extra_info")
        merged = ModelForwardExtraLogInfo(dict(prev) if isinstance(prev, Mapping) else {})
        merged.update(info_updates)
        output["extra_info"] = merged


def assemble_backbone_outputs(
    output: dict[str, Any],
    *,
    draft_out: DraftHeadOutput | None,
    aux_loss: Any | None,
    aux_args: tuple[Any, Any, int],
    router_logits_list: list[dict[str, torch.Tensor]] | None,
    is_moe: bool,
    is_domino: bool,
    keep_router: bool,
) -> ModelOutputs:
    """Assemble ``ModelOutputs`` / ``MoEModelOutputs`` after lm_head and draft
    head execution."""
    if is_moe and is_domino and keep_router:
        rls = router_logits_list or []
        names = list(rls[0].keys()) if rls and rls[0] else []
        output["router_logits"] = {
            name: torch.stack([rl[name].detach() for rl in rls], dim=0).unsqueeze(0) for name in names
        }
    if draft_out is not None:
        merge_draft_output(output, draft_out, is_moe=is_moe)

    if not is_moe:
        return ModelOutputs(**output)
    if aux_loss is not None:
        balancing_ctx, z_ctx, non_pad_token = aux_args
        bal, zl, tpe = aux_loss.finalize(balancing_ctx=balancing_ctx, z_ctx=z_ctx, non_pad_token=non_pad_token)
        if bal is not None:
            output["balancing_loss"] = bal
        if zl is not None:
            output["z_loss"] = zl
        output["tokens_per_expert_global"] = tpe
        by_spec = getattr(aux_loss, "tokens_per_expert_by_spec", None)
        if by_spec:
            output["tokens_per_expert_by_spec"] = dict(by_spec)
    if keep_router and output.get("router_logits"):
        for layer_name, r_logits in list(output["router_logits"].items()):
            if torch.is_tensor(r_logits):
                if r_logits.ndim == 2:
                    output["router_logits"][layer_name] = r_logits.detach().unsqueeze(0)
                elif r_logits.requires_grad:
                    output["router_logits"][layer_name] = r_logits.detach()
    return MoEModelOutputs(**output)
