"""Dry-run checks for stage-specific compile warmup launcher settings."""

import os
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


WORKER = REPO / "examples/v1/scripts/ncp_dense_9b_longctx/worker.sh"


class TestCompileWarmupLauncher:
    @staticmethod
    def _run(
        stages: str, overrides: dict[str, str] | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        env = {**os.environ}
        common = {
            "SP_SIZE",
            "GLOBAL_BATCH_SIZE",
            "GLOBAL_BATCH_TOKENS",
            "TOTAL_STEP",
            "PHASE_STEPS",
            "HSDP_SHARDING_SIZE",
            "GRADIENT_ACCUMULATION_NO_SYNC",
            "NO_SYNC",
            "RESHARD_AFTER_FORWARD",
            "MUON_ENABLE_ALL2ALL",
            "MICRO_BATCH_SIZE",
            "CHECKPOINT_INTERVAL",
            "START_STAGE2_FROM",
            "DIRECT_STAGE2",
            "PERF_ONLY",
            "FLA_CACHE_MODE",
            "NODE_RANK",
        }
        for key in list(env):
            if key.startswith(("XTUNER_", "NCP_", "STAGE1_", "STAGE2_")) or key in common:
                del env[key]
        env.update(
            {
                "DRY_RUN": "1",
                "CODE_DIR": str(REPO),
                "NNODES": "16",
                "NODE_RANK": "0",
                "NCP_STAGES": stages,
                "PERF_ONLY": "0",
            }
        )
        if stages == "2":
            env["START_STAGE2_FROM"] = "/path/to/dry-parent"
        env.update(overrides or {})
        result = subprocess.run(["bash", str(WORKER)], env=env, capture_output=True, text=True, timeout=20)
        if check:
            result.check_returncode()
        return result

    @staticmethod
    def _values(output: str) -> dict[int, dict[str, str]]:
        stages: dict[int, dict[str, str]] = {}
        current = 0
        for line in output.splitlines():
            if line.startswith("STAGE="):
                current = int(line.split()[0].split("=", 1)[1])
                stages[current] = {}
            if current and line.startswith(("STAGE=", "DYNAMIC_SEQUENCE=", "WARMUP_GC=", "PERF_ONLY=")):
                stages[current].update(token.split("=", 1) for token in line.split())
        return stages

    def test_paired_defaults_keep_stage1_and_enable_stage2_gc_without_cache_release(self) -> None:
        stages = self._values(self._run("1,2").stdout)
        assert stages[1]["COMPILE_WARMUP_PLAN"].endswith("stage1_compile_warmup_sp8.json")
        assert stages[2]["COMPILE_WARMUP_PLAN"].endswith("stage2_compile_warmup_sp16.json")
        assert stages[1]["DYNAMIC_SEQUENCE"] == "1"
        assert stages[2]["DYNAMIC_SEQUENCE"] == "0"
        assert stages[1]["WARMUP_GC"] == "0"
        assert stages[2]["WARMUP_GC"] == "1"
        assert stages[1]["WARMUP_RELEASE_CUDA_CACHE"] == "0"
        assert stages[2]["WARMUP_RELEASE_CUDA_CACHE"] == "0"
        assert all(stage["PERF_ONLY"] == "0" for stage in stages.values())

    def test_stage_specific_cleanup_overrides_common_settings(self) -> None:
        stages = self._values(
            self._run(
                "1,2",
                {
                    "XTUNER_COMPILE_WARMUP_GC_COLLECT": "1",
                    "XTUNER_COMPILE_WARMUP_RELEASE_CUDA_CACHE": "1",
                    "XTUNER_STAGE1_COMPILE_WARMUP_GC_COLLECT": "0",
                    "XTUNER_STAGE1_COMPILE_WARMUP_RELEASE_CUDA_CACHE": "0",
                    "XTUNER_STAGE2_COMPILE_WARMUP_RELEASE_CUDA_CACHE": "0",
                },
            ).stdout
        )
        assert stages[1]["WARMUP_GC"] == "0"
        assert stages[2]["WARMUP_GC"] == "1"
        assert all(stage["WARMUP_RELEASE_CUDA_CACHE"] == "0" for stage in stages.values())

    def test_stage2_other_sp_generates_matching_plan(self) -> None:
        stages = self._values(self._run("2", {"STAGE2_SP_SIZE": "32"}).stdout)
        assert stages[2]["COMPILE_WARMUP_PLAN"].endswith("stage2_compile_warmup_sp32.json")

    def test_stage2_warmup_can_be_explicitly_disabled(self) -> None:
        stages = self._values(
            self._run(
                "2",
                {
                    "STAGE2_SP_SIZE": "32",
                    "XTUNER_STAGE2_COMPILE_WARMUP": "0",
                },
            ).stdout
        )
        assert stages[2]["COMPILE_WARMUP_PLAN"] == "off"

    def test_explicit_stage2_plan_is_forwarded(self) -> None:
        stages = self._values(
            self._run(
                "2",
                {
                    "STAGE2_SP_SIZE": "32",
                    "XTUNER_STAGE2_COMPILE_WARMUP_PLAN": "/tmp/sp32-real.json",
                },
            ).stdout
        )
        assert stages[2]["COMPILE_WARMUP_PLAN"] == "/tmp/sp32-real.json"
