"""MoE recompute-layer accounting must skip frozen MTP layers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from xtuner.v1.model.moe.moe import MoE
from xtuner.v1.module.mtp import MTPConfig


def _stub_model(*, num_layers: int, mtp_config: MTPConfig | None, recompute_ratio: float = 1.0) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=num_layers, mtp_config=mtp_config),
        fsdp_config=SimpleNamespace(recompute_ratio=recompute_ratio),
        mtp_block=object() if mtp_config is not None else None,
    )


class TestMoEFrozenMtpRecompute:
    @pytest.mark.parametrize("share_weights", [False, True])
    def test_frozen_mtp_last_decoder_layer_is_not_recomputed(self, share_weights: bool):
        model = _stub_model(
            num_layers=4,
            mtp_config=MTPConfig(num_layers=2, share_weights=share_weights, frozen=True),
        )
        assert MoE._should_recompute(model, layer_idx=3, mtp_idx=None) is False
        assert MoE._should_recompute(model, layer_idx=2, mtp_idx=None) is True
        assert MoE._should_recompute(model, layer_idx=None, mtp_idx=0) is False
        assert MoE._mtp_training_enabled.fget(model) is False

    @pytest.mark.parametrize("share_weights", [False, True])
    def test_active_mtp_keeps_existing_layer_counting(self, share_weights: bool):
        model = _stub_model(
            num_layers=4,
            mtp_config=MTPConfig(num_layers=2, share_weights=share_weights, frozen=False),
        )
        total_layers = 4 + (1 if share_weights else 2)
        assert MoE._should_recompute(model, layer_idx=3, mtp_idx=None) is True
        last_global = total_layers - 1
        if last_global < 4:
            assert MoE._should_recompute(model, layer_idx=last_global, mtp_idx=None) is False
        else:
            assert MoE._should_recompute(model, layer_idx=None, mtp_idx=last_global - 4) is False
        assert MoE._should_recompute(model, layer_idx=None, mtp_idx=0) is (
            4 < total_layers - 1 and 4 < int(total_layers * 1.0)
        )
        assert MoE._mtp_training_enabled.fget(model) is True

    def test_no_mtp_unchanged(self):
        model = _stub_model(num_layers=3, mtp_config=None)
        assert MoE._should_recompute(model, layer_idx=2, mtp_idx=None) is False
        assert MoE._should_recompute(model, layer_idx=1, mtp_idx=None) is True
        assert MoE._mtp_training_enabled.fget(model) is False
