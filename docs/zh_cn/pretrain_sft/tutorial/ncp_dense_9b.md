# NCP Dense 9B（64K / 256K SFT 与 8K）

NCP Dense 9B 是基于 xtuner v1 训练的 9B 稠密概念模型。完整的配方、数据格式和
环境变量说明见 `examples/v1/scripts/ncp_dense_9b_longctx/README.md`。

## 数据准备

使用打包工具将预分词 JSONL 文档打包为 NCP 数值 NPY 格式：

```bash
python -m xtuner.v1.datasets.ncp_pack --input docs.jsonl --output packed-8k --sequence-length 8192
python -m xtuner.v1.datasets.ncp_pack --input docs.jsonl --output packed-64k --sequence-length 65536
```

每行包含 `L + 1` 个源 token、长度为 `L` 的 loss mask、按文档重置的 position IDs
以及 `cu_seqlens` 文档边界；数据集加载时会校验这些约束。

## 启动训练

通过 `pip install -e ".[ncp]"` 安装 NCP 依赖，并确保环境中具备镜像所带依赖
（flash-attn v3、causal-conv1d、CUDA 12.8、PyTorch 2.9.1）。

- 8K：`bash examples/v1/scripts/ncp_dense_9b_longctx/run_8k.sh`
- 64K SFT：`NCP_STAGE=1 ... bash examples/v1/scripts/ncp_dense_9b_longctx/run_sft.sh`
- 256K SFT：`NCP_STAGE=2 ... bash examples/v1/scripts/ncp_dense_9b_longctx/run_sft.sh`

环境变量与两阶段 `worker.sh` 高级入口请参考示例目录 README。

## Validation

See `examples/v1/scripts/ncp_dense_9b_longctx/VALIDATION.md` for the 16× H200 validation report (8K, 64K, 256K SP16/SP8, HF export checks).
