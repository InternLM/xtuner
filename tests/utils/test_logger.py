"""XTuner logger 的公开行为测试。

TestEnqueueLogger: `get_logger()` 在真实 `enqueue=True` 下记录可 pickle 与不可 pickle 异常时，
都完整保留原始异常与堆栈。
"""

from ray.exceptions import ActorDiedError, RayTaskError

from xtuner.v1.utils import get_logger


class TestEnqueueLogger:
    """enqueue=True 时异常日志仍能送达 sink。"""

    def test_unpicklable_ray_exception_keeps_full_traceback(self, tmp_path):
        # Ray 动态生成的 RayTaskError 子类无法 pickle；整条异常日志仍应保留原异常与栈。
        logger = get_logger()
        log_file = tmp_path / "dynamic.log"
        handler_id = logger.add(log_file, format="{message}", enqueue=True, backtrace=False, diagnose=False)
        try:
            try:
                raise RayTaskError("shutdown", "actor died on worker", ActorDiedError()).make_dual_exception_instance()
            except RayTaskError:
                logger.exception("rollout shutdown failed")
        finally:
            logger.remove(handler_id)
        text = log_file.read_text()
        assert text.startswith("rollout shutdown failed\n")
        assert "Traceback (most recent call last)" in text
        assert "RayTaskError(ActorDiedError)" in text
        assert "actor died on worker" in text

    def test_picklable_exception_keeps_structured_traceback(self, tmp_path):
        # 普通异常仍由 loguru 的 {exception} 渲染，message 不会被追加堆栈。
        logger = get_logger()
        log_file = tmp_path / "normal.log"
        handler_id = logger.add(
            log_file, format="{message}\n{exception}", enqueue=True, backtrace=False, diagnose=False
        )
        try:
            try:
                raise ValueError("normal backend failure")
            except ValueError:
                logger.exception("shutdown failed")
        finally:
            logger.remove(handler_id)
        text = log_file.read_text()
        assert text.startswith("shutdown failed\nTraceback (most recent call last)")
        assert "ValueError: normal backend failure" in text
        assert text.count("shutdown failed") == 1
