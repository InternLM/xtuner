"""Local training accepts any absolute output path on mounted storage."""

import ast
from pathlib import Path

import pytest


class TestLocalTrainingStorage:
    @staticmethod
    def _validate(path: str, backend: str, world_size: int = 8) -> None:
        config = Path(__file__).resolve().parents[2] / "examples/v1/config/ncp_dense_9b_muon_s1s2.py"
        tree = ast.parse(config.read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_validate_training_output"
        )
        namespace = {"Path": Path}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(config), "exec"), namespace)
        namespace["_validate_training_output"](Path(path), backend, world_size)

    def test_local_backend_accepts_existing_mount(self) -> None:
        self._validate("/path/to/output-a/stage1-test", "local")

    @pytest.mark.parametrize("path", ["relative/output", "/", "/tmp/run/../other"])
    def test_local_backend_rejects_invalid_output(self, path: str) -> None:
        with pytest.raises(ValueError, match="absolute non-root"):
            self._validate(path, "local")

    def test_local_backend_accepts_non_eight_gpu_world(self) -> None:
        self._validate("/tmp/stage1-test", "local", 16)

    def test_scheduler_backend_accepts_absolute_path(self) -> None:
        self._validate("/path/to/output-b/stage1-test", "scheduler", 64)
