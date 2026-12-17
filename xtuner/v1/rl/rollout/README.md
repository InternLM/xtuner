# SessionServer 文本前缀查询

普通文本轮次在请求准备和响应提交时调用 `RolloutTraceStore.search_text`。命中路径的节点保留在 Store，跨进程只传 `TextPrefix`。原始 `search` 和训练导出保留各自接口。

| 模式       | 用途                                   | 额外返回                                                           |
| ---------- | -------------------------------------- | ------------------------------------------------------------------ |
| `prepare`  | 拼接原始前缀和新增 token               | 原始前缀 token IDs                                                 |
| `trace`    | 切分专家路由                           | 无                                                                 |
| `trace_mm` | 判断文本轮次能否成为后续图文请求的前缀 | 原始 token IDs、路径兼容性、专家布局和最后一个有效终点的消息及工具 |

所有模式都返回命中字符数、有效片段数、token 数和路由完整性。字符数用于截取渲染后的字符串，token 数用于切分路由。存在路由缺失时，推理端不能跳过前缀的路由计算。只释放父节点后，仍可能匹配到没有有效片段的文本路径。

回归见 `tests/rl/test_trace_store.py::TestTextPrefix`、`tests/rl/test_session_server_trace.py` 和 `tests/rl/test_session_server_multimodal.py::TestMultimodalTITO`。
