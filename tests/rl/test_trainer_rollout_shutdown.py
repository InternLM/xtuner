"""Public fit must close owned backends and remove only its proxy routes.

Controller shutdown also keeps releasing live workers and proxy routes when another worker is already dead.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from uuid import uuid4

import pytest
import ray

from xtuner.v1._writer import JsonlWriter
from xtuner.v1.rl.rollout.controller import RolloutController
from xtuner.v1.rl.rollout.health_manager import RolloutHealthManager
from xtuner.v1.rl.rollout.proxy_manager import RolloutProxyManager
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry
from xtuner.v1.train.rl_trainer import RLColocateTrainer, RLDisaggregatedTrainer
from xtuner.v1.utils import get_logger


@pytest.fixture(scope="module")
def cpu_ray():
    ray.init(
        address="local",
        num_cpus=2,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir="/tmp/ray-fit-close-" + uuid4().hex[:8],
        log_to_driver=False,
    )
    yield
    ray.shutdown()


@pytest.mark.parametrize("trainer_type", [RLColocateTrainer, RLDisaggregatedTrainer])
@pytest.mark.parametrize(
    "training_error,shutdown_error",
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
        ("cancel", False),
        ("cancel", True),
    ],
)
def test_fit_retires_owned_routes_and_preserves_training_failure(
    cpu_ray, tmp_path, trainer_type, training_error, shutdown_error
):
    routes = {"unrelated-model": {"http://unrelated"}}

    class Proxy(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = body["model_name"]
            if self.path.endswith("/new"):
                routes.setdefault(model, set()).add(body["api_base"])
            elif "api_base" in body:
                routes.get(model, set()).discard(body["api_base"])
                if not routes.get(model):
                    routes.pop(model, None)
            else:
                routes.pop(model, None)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"code":0}')

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    stopped = tmp_path / "backend-stopped"

    @ray.remote(num_cpus=0, num_gpus=0)
    class ExternalModel:
        def shutdown(self, *, stop_session_server):
            assert stop_session_server
            stopped.write_text("backend and SessionServer stopped")
            if shutdown_error:
                raise RuntimeError("external backend shutdown failed")

    # The external model/proxy are CPU fixtures; registry, health manager,
    # controller.shutdown and proxy registration/deletion use production code.
    class CpuController(RolloutController):
        def __init__(self, worker):
            process = RolloutServerProcess(0, (0,), (0,))
            self.registry = RolloutWorkerRegistry(
                rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),))
            )
            self.registry.register_started_servers(
                init_results=[RolloutWorkerInitResult(0, "http://backend", "http://session")], workers_by_rank=[worker]
            )
            config = SimpleNamespace(
                model_name="owned-model",
                routed_proxy_url=url,
                routed_proxy_admin_url=url,
                worker_log_dir=None,
                cross_weight_update_rollout=None,
                session_affinity=False,
                health_check_interval_seconds=1,
                health_check_timeout_seconds=1,
                health_check_failure_threshold=0,
            )
            self.health_manager = RolloutHealthManager(config, self.registry)
            self.proxy_manager = RolloutProxyManager(config)
            self.proxy_manager.replace_registered_session_urls(["http://session"])

    worker = ExternalModel.remote()
    controller = ray.remote(num_cpus=0, num_gpus=0, concurrency_groups={"generate": 1})(CpuController).remote(worker)
    # An ordinary controller RPC certifies construction without model probing.
    ray.get(controller.get_weight_update_targets.remote())
    assert "owned-model" in routes

    class CpuTraining(trainer_type):
        def __init__(self):
            self._debug_train = False
            self.rollout_controller = controller
            self._exp_tracker = JsonlWriter(tmp_path / "tracking")
            self.logger = get_logger()

        async def _fit(self):
            await asyncio.sleep(0)
            if training_error == "cancel":
                raise asyncio.CancelledError()
            if training_error:
                raise ValueError("original training failure")

    try:
        trainer = CpuTraining()
        if training_error == "cancel":
            with pytest.raises(asyncio.CancelledError):
                trainer.fit()
        elif training_error:
            with pytest.raises(ValueError, match="original training failure"):
                trainer.fit()
        elif shutdown_error:
            with pytest.raises(ray.exceptions.RayTaskError, match="external backend shutdown failed"):
                trainer.fit()
        else:
            trainer.fit()
        assert stopped.read_text() == "backend and SessionServer stopped"
        assert routes == {"unrelated-model": {"http://unrelated"}}
    finally:
        ray.kill(controller, no_restart=True)
        ray.kill(worker, no_restart=True)
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("trainer_type", [RLColocateTrainer, RLDisaggregatedTrainer])
def test_debug_training_can_finish_without_a_rollout_controller(tmp_path, trainer_type):
    class DebugTraining(trainer_type):
        def __init__(self):
            self._debug_train = True
            self._exp_tracker = JsonlWriter(tmp_path / "tracking")

        async def _fit(self):
            await asyncio.sleep(0)

    DebugTraining().fit()


class TestRolloutControllerShutdown:
    """RolloutController.shutdown 在部分 worker 已死时仍完成其余资源释放。"""

    def test_dead_worker_does_not_block_live_worker_or_proxy_close(self, cpu_ray, tmp_path):
        # 节点先于 driver 收到 SIGTERM 时，已死 worker 不应阻断存活 worker 与 proxy 路由的释放。
        routes = {"unrelated-model": {"http://unrelated"}}

        class Proxy(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = body["model_name"]
                if self.path.endswith("/new"):
                    routes.setdefault(model, set()).add(body["api_base"])
                elif "api_base" in body:
                    routes.get(model, set()).discard(body["api_base"])
                    if not routes.get(model):
                        routes.pop(model, None)
                else:
                    routes.pop(model, None)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"code":0}')

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        stopped = tmp_path / "alive-stopped"

        @ray.remote(num_cpus=0, num_gpus=0)
        class ExternalModel:
            def shutdown(self, *, stop_session_server):
                assert stop_session_server
                stopped.write_text("alive backend stopped")

        class CpuController(RolloutController):
            def __init__(self, workers):
                processes = tuple(RolloutServerProcess(rank, (rank,), (rank,)) for rank in (0, 1))
                self.registry = RolloutWorkerRegistry(
                    rollout_topology=RolloutTopology((RolloutEngine((0, 1), "unused", processes),))
                )
                self.registry.register_started_servers(
                    init_results=[
                        RolloutWorkerInitResult(0, "http://backend-0", "http://session-0"),
                        RolloutWorkerInitResult(1, "http://backend-1", "http://session-1"),
                    ],
                    workers_by_rank=list(workers),
                )
                config = SimpleNamespace(
                    model_name="owned-model",
                    routed_proxy_url=url,
                    routed_proxy_admin_url=url,
                    worker_log_dir=None,
                    cross_weight_update_rollout=None,
                    session_affinity=False,
                    health_check_interval_seconds=1,
                    health_check_timeout_seconds=1,
                    health_check_failure_threshold=0,
                )
                self.health_manager = RolloutHealthManager(config, self.registry)
                self.proxy_manager = RolloutProxyManager(config)
                self.proxy_manager.replace_registered_session_urls(["http://session-0"])
                self.logger = get_logger()

        dead = ExternalModel.remote()
        alive = ExternalModel.remote()
        # rank 0 先死：关闭循环必须先遇到已死 worker，再继续处理 rank 1 的存活 worker。
        controller = ray.remote(num_cpus=0, num_gpus=0, concurrency_groups={"generate": 1})(CpuController).remote(
            [dead, alive]
        )
        try:
            ray.get(controller.get_weight_update_targets.remote())
            assert "owned-model" in routes
            ray.kill(dead, no_restart=True)

            ray.get(controller.shutdown.remote())

            assert stopped.read_text() == "alive backend stopped"
            assert routes == {"unrelated-model": {"http://unrelated"}}
        finally:
            ray.kill(controller, no_restart=True)
            ray.kill(alive, no_restart=True)
            server.shutdown()
            server.server_close()
            thread.join()
