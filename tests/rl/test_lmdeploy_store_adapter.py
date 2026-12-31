from argparse import Namespace
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from lmdeploy.messages import KVTransferConfig

from xtuner.v1.rl.rollout.lmdeploy import LMDeployWorker
from xtuner.v1.rl.rollout.worker import RolloutConfig


def resolve(extra: dict[str, Any], r3: bool = False, backend: str = "pytorch", **ssm: Any) -> Namespace:
    cfg = RolloutConfig(
        env="store-test",
        model_path="/model",
        expert_parallel_size=4,
        tensor_parallel_size=1,
        rollout_max_batch_size_per_instance=64,
        enable_return_routed_experts=r3,
        extra_rollout_config={"lmdeploy_backend": backend, **extra},
        **ssm,
    )
    topology = LMDeployWorker.build_rollout_topology(
        cfg, [(r, r) for r in range(8)], {r: f"127.0.0.1:{19000 + r}" for r in range(8)}
    )
    shell = SimpleNamespace(
        config=cfg,
        accelerator="GPU",
        server_launch_spec=topology.server_launch_specs()[0],
        model_name=cfg.model_name,
        host="127.0.0.1",
        server_port=19000,
        api_keys=None,
    )
    with (
        patch("xtuner.v1.rl.rollout.lmdeploy.ray.get_runtime_context", return_value=SimpleNamespace(namespace="test")),
        patch("ray.util.get_current_placement_group", return_value=object()),
        patch("xtuner.v1.rl.rollout.lmdeploy.placement_group_table", return_value={"name": "test"}),
    ):
        return LMDeployWorker._transform_rollout_config_to_server_configs(shell)


def transfer() -> dict[str, Any]:
    return {
        "kv_connector": "MooncakeStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"mooncake_config_path": "/private/store.json", "cache_prefix": "test"},
    }


class TestLMDeployStoreAdapter:
    def test_disabled_unchanged_and_allows_r3(self) -> None:
        assert resolve({}, r3=True).backend_config.kv_transfer_config is None

    def test_store_passes_to_real_engine_without_mutating_user_config(self) -> None:
        data = transfer()
        before = deepcopy(data)
        a = resolve({"lmdeploy_kv_transfer_config": data}).backend_config.kv_transfer_config
        b = resolve({"lmdeploy_kv_transfer_config": data}).backend_config.kv_transfer_config
        assert data == before and a.kv_connector == "MooncakeStoreConnector"
        assert a.kv_connector_extra_config["rl_weight_versioning"] is True
        assert a.kv_connector_extra_config["weight_version"] != b.kv_connector_extra_config["weight_version"]

    def test_dataclass_input(self) -> None:
        value = KVTransferConfig(**transfer())
        got = resolve({"lmdeploy_kv_transfer_config": value}).backend_config.kv_transfer_config
        assert got is not value and "weight_version" not in value.kv_connector_extra_config

    def test_r3_requires_real_store_sidecars(self) -> None:
        value = resolve({"lmdeploy_kv_transfer_config": transfer()}, r3=True).backend_config.kv_transfer_config
        assert value.kv_connector_extra_config["store_routed_experts"] is True
        assert value.kv_connector_extra_config["rl_weight_versioning"] is True

    def test_rejects_unknown_connector(self) -> None:
        bad = transfer()
        bad["kv_connector"] = "Unknown"
        with pytest.raises(ValueError, match="MooncakeStoreConnector only"):
            resolve({"lmdeploy_kv_transfer_config": bad})

    def test_small_cache_and_decode_save_options_reach_engine_without_store(self) -> None:
        got = resolve(
            {"lmdeploy_num_gpu_blocks": 4100},
            prefix_cache_state_budget=2,
            prefix_cache_decode_state_interval=8192,
            prefix_cache_decode_save_first=True,
            prefill_save_last_only=False,
            prefill_save_alignment=512,
        ).backend_config
        assert got.kv_transfer_config is None
        assert got.num_gpu_blocks == 4100 and got.prefix_cache_state_budget == 2
        assert got.prefix_cache_decode_state_interval == 8192 and got.prefix_cache_decode_save_first
        assert got.prefill_save_alignment == 512 and not got.prefill_save_last_only

    def test_last_prefill_checkpoint_option_is_not_a_generate_api_kwarg(self) -> None:
        cfg = resolve({}, prefill_save_last_only=True)
        assert cfg.backend_config.prefill_save_last_only is True

    def test_offload_reuses_only_explicit_committed_version(self) -> None:
        from unittest.mock import Mock

        worker = LMDeployWorker.__new__(LMDeployWorker)
        worker._sleep = Mock()
        worker.offload(weight_version="committed-v1")
        worker._sleep.assert_called_once_with(level=1, weight_version="committed-v1")
        worker._sleep.reset_mock()
        worker.offload()
        worker._sleep.assert_called_once_with(level=2, weight_version=None)

    def test_offload_preserves_weights_without_store_version(self) -> None:
        from unittest.mock import Mock

        worker = LMDeployWorker.__new__(LMDeployWorker)
        worker._sleep = Mock()
        worker.offload(preserve_weights=True)
        worker._sleep.assert_called_once_with(level=1, weight_version=None)

    @pytest.mark.parametrize(
        "name",
        [
            "prefill_save_alignment",
            "prefill_save_last_only",
            "prefix_cache_decode_save_first",
            "prefix_cache_decode_state_interval",
            "prefix_cache_state_budget",
        ],
    )
    @pytest.mark.parametrize("top_level", [False, True])
    def test_rejects_legacy_ssm_options(self, name: str, top_level: bool) -> None:
        with pytest.raises(ValueError, match=f"top-level RolloutConfig.{name}"):
            RolloutConfig(
                env="test",
                model_path="/model",
                context_length=1024,
                extra_rollout_config={f"lmdeploy_{name}": 9},
                **(
                    {name: True if name in {"prefill_save_last_only", "prefix_cache_decode_save_first"} else 2}
                    if top_level
                    else {}
                ),
            )

    def test_controller_forwards_weight_preservation_without_version(self) -> None:
        from unittest.mock import Mock

        from xtuner.v1.rl.rollout.controller import RolloutController

        controller = SimpleNamespace(
            config=SimpleNamespace(cross_weight_update_rollout=None), _broadcast_to_workers=Mock()
        )
        RolloutController.offload(controller, preserve_weights=True)
        assert controller._broadcast_to_workers.call_args.kwargs == {"preserve_weights": True}

    def test_sleep_reports_bounded_error(self) -> None:
        worker = SimpleNamespace(server_url="http://localhost", endpoints={"sleep": "sleep"}, api_keys=None)
        with patch(
            "xtuner.v1.rl.rollout.lmdeploy.requests.post",
            return_value=SimpleNamespace(status_code=409, text="pending commit\n" + "x" * 1000),
        ):
            with pytest.raises(RuntimeError, match="HTTP 409: pending commit") as error:
                LMDeployWorker._sleep(worker, 1, "v1")
        assert len(str(error.value)) < 600 and "\n" not in str(error.value)

    @pytest.mark.parametrize("as_dict", [True, False])
    def test_shared_flag(self, as_dict: bool) -> None:
        data = transfer()
        data["kv_connector_extra_config"]["rl_share_across_engines"] = True
        config = RolloutConfig(
            env="test",
            context_length=1024,
            model_path="/model",
            extra_rollout_config={"lmdeploy_kv_transfer_config": data if as_dict else KVTransferConfig(**data)},
        )
        assert config.is_shared_rl_store_enabled
