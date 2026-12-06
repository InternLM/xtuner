import os
import threading
from pathlib import Path
from typing import Annotated

import ray
import torch.distributed as dist
from cyclopts import App, Parameter
from cyclopts.group import Group

from xtuner.v1.rl.rollout.trace_store import get_store
from xtuner.v1.rl.utils import register_cleanup
from xtuner.v1.utils import Config
from xtuner.v1.utils.memory_watch import monitor_rank_memory
from xtuner.v1.utils.track_rl_mem import monitor_actor_memory


app = App(
    help="XTuner's entry point for fine-tuning and training, launched using configuration files or arguments.",
)


def rl_monitor_actor_memory(
    work_dir,
    interval: int = 60,
    actor_distribution_stable_rounds: int = 8,
    actor_distribution_interval_multiplier: int = 3,
):
    try:
        monitor_actor_memory(
            work_dir=work_dir,
            interval=interval,
            actor_distribution_stable_rounds=actor_distribution_stable_rounds,
            actor_distribution_interval_multiplier=actor_distribution_interval_multiplier,
        )
    except Exception as exc:
        print(f"Actor memory monitor stopped due to error: {exc}")


@app.default()
def main(
    *,
    config: Annotated[Path, Parameter(group=Group("config-path", sort_key=0))],
    work_dir: str | None = None,
    num_workers: int | None = None,
):
    if not ray.is_initialized():
        ray.init(address="auto")

    if os.getenv("XTUNER_RL_MEM_DIR"):
        interval = int(os.getenv("XTUNER_RL_MEM_INTERVAL", "60"))
        track_thread = threading.Thread(
            target=rl_monitor_actor_memory,
            args=(os.getenv("XTUNER_RL_MEM_DIR"), interval),
        )
        track_thread.daemon = True
        track_thread.start()

    cfg = Config.fromfile(config)
    if work_dir is not None:
        cfg.trainer.work_dir = work_dir
    if num_workers is not None and hasattr(cfg.trainer, "resources"):
        cfg.trainer.resources.num_workers = num_workers
    # Shared traces belong to the training driver, so replacing a model's
    # SessionServer cannot destroy the Store actor and its live ObjectRefs.
    get_store()
    trainer = cfg.trainer.build()
    with monitor_rank_memory(trainer.exp_dir):
        trainer.fit()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    register_cleanup()
    app(exit_on_error=False)
