# Agent Rollout 可观测性

独立的 JSONL 事件以 `(run_id, session_id)` 关联执行结果和训练准入。阶段退出时恢复上下文并把业务异常和取消交还原调用方。可选 OpenTelemetry 导出受 OTLP 超时配置约束。

## 使用

在训练使用的 Python 环境和 XTuner `PYTHONPATH` 下运行；输入目录可以包含多级实验日志目录。输出到操作者可写的位置，无需修改集群产生的日志。

```bash
python -m xtuner.v1.rl.observability "$RUN_DIR" --output progress/rollout_summary.json
python -m xtuner.v1.rl.observability "$RUN_DIR" --session "$SID"
python -m xtuner.v1.rl.observability "$RUN_DIR" --details --ray-address "$RAY_ADDRESS"
```

`--details` 包含逐 Attempt 记录，`--session` 只统计并显示指定 SID。默认解题成功阈值为 1，可用 `--success-threshold` 调整。缺少父端终态时，离线报告仅提供最后观测到的状态与阶段，不把它推断为失败或当前仍存活。可选 Ray State API 查询用于区分当前排队、运行、节点/worker 丢失及终态日志缺失；状态被淘汰或 API 不可用时保留未知，并报告查询结果。实时状态不改写已持久化的执行统计。
