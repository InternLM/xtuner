"""Config behavior tests for GDP PDF agentic RL default rubric baseline."""

from __future__ import annotations

import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from xtuner.v1.rl.judger import RubricJudgerConfig


_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "qwen35_vl_gdp_agentic_smoke.py"


class TestGdpConfigDefaults(unittest.TestCase):
    """Verify GDP recipe defaults to v2 policy + on_failure='zero' without altering generic RubricJudger."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_cfg = Path(self._tmp.name) / "gdp_dummy_config.json"
        self.data_cfg.write_text(
            json.dumps(
                {
                    "gdp_pdf": {
                        "annotation": ["/tmp/dummy.jsonl"],
                        "media_root": "/tmp",
                        "sample_ratio": 1.0,
                    }
                }
            )
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _load_process_judger_cfg(self, extra_env: dict[str, str] | None = None) -> RubricJudgerConfig:
        env = {k: v for k, v in os.environ.items() if not k.startswith("JUDGE_")}
        env["DATA_PATH"] = str(self.data_cfg)
        env["XTUNER_USE_LMDEPLOY"] = "1"
        if extra_env:
            env.update(extra_env)
        with patch.dict(os.environ, env, clear=True):
            ns = runpy.run_path(str(_CONFIG_PATH))
        return ns["judger_config"].branches["process"]

    def test_generic_rubric_judger_config_keeps_raise_default(self):
        cfg = RubricJudgerConfig(
            judger_name="process",
            endpoint="http://127.0.0.1:18000/v1/chat/completions",
            model="Qwen3.5-9B",
        )
        self.assertEqual(cfg.on_failure, "raise")
        self.assertIsNone(cfg.orig_type_mapping)
        self.assertIsNone(cfg.severity_weights)
        self.assertIsNone(cfg.dodged_bullet_weight)
        self.assertIsNone(cfg.dodged_bullet_severity_weights)

    def test_gdp_config_defaults_to_v2_policy_and_zero_on_failure(self):
        cfg = self._load_process_judger_cfg()
        self.assertEqual(cfg.judger_name, "process")
        self.assertEqual(cfg.on_failure, "zero")
        self.assertEqual(
            cfg.orig_type_mapping,
            {"Primary Intent": "answer_coverage", "Dodged Bullet": "dodged_bullet"},
        )
        self.assertEqual(
            cfg.severity_weights,
            {"Certain dealbreaker": 1.0, "Possible dealbreaker": 0.6, "Unlikely dealbreaker": 0.3},
        )
        self.assertEqual(cfg.dodged_bullet_weight, 0.6)
        self.assertIsNone(cfg.dodged_bullet_severity_weights)
        # Confirm recipe config has no runtime dependency on PRM modules
        self.assertNotIn("xtuner.v1.rl.judger.prm", sys.modules)
        self.assertNotIn("prm_server", sys.modules)

    def test_gdp_config_env_overrides_work(self):
        cfg_tiered = self._load_process_judger_cfg(
            {"JUDGE_ON_FAILURE": "raise", "JUDGE_RUBRIC_POLICY": "v2_tiered_db"}
        )
        self.assertEqual(cfg_tiered.on_failure, "raise")
        self.assertEqual(
            cfg_tiered.dodged_bullet_severity_weights,
            {"Certain dealbreaker": 1.0, "Possible dealbreaker": 0.6, "Unlikely dealbreaker": 0.3},
        )

        cfg_none = self._load_process_judger_cfg({"JUDGE_RUBRIC_POLICY": "none"})
        self.assertIsNone(cfg_none.orig_type_mapping)
        self.assertIsNone(cfg_none.severity_weights)
        self.assertIsNone(cfg_none.dodged_bullet_weight)
        self.assertIsNone(cfg_none.dodged_bullet_severity_weights)


if __name__ == "__main__":
    unittest.main()
