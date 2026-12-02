"""A training driver does not own an externally launched Ray cluster."""

from unittest.mock import patch

from xtuner.v1.rl.utils.ray_utils import close_ray


def test_driver_cleanup_does_not_stop_other_ray_jobs() -> None:
    commands = []

    # Ray and host processes are external boundaries. Never execute the old
    # global stop during this regression: other jobs may share this host.
    with (
        patch("ray.is_initialized", return_value=True),
        patch("ray.shutdown"),
        patch("subprocess.run", side_effect=lambda *args, **kwargs: commands.append(args)),
    ):
        close_ray()

    assert commands == []
