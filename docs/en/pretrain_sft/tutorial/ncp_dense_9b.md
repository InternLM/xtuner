# NCP Dense 9B (64K / 256K SFT and 8K)

NCP Dense 9B is a dense 9B-parameter concept model trained with the xtuner v1
stack. This page summarizes the training entry points; the detailed recipe,
data schema and environment variable reference live in
`examples/v1/scripts/ncp_dense_9b_longctx/README.md`.

## Data preparation

Pack pre-tokenized JSONL documents into the NCP numeric NPY layout:

```bash
python -m xtuner.v1.datasets.ncp_pack --input docs.jsonl --output packed-8k --sequence-length 8192
python -m xtuner.v1.datasets.ncp_pack --input docs.jsonl --output packed-64k --sequence-length 65536
```

Each row stores `L + 1` tokens, `L` loss-mask entries, per-document reset
position IDs and `cu_seqlens` boundaries. The dataset validates the schema on
load.

## Launching

Install the NCP dependencies with `pip install -e ".[ncp]"` plus the image
dependencies (flash-attn v3, causal-conv1d, CUDA 12.8, PyTorch 2.9.1).

- 8K: `bash examples/v1/scripts/ncp_dense_9b_longctx/run_8k.sh`
- 64K SFT: `NCP_STAGE=1 ... bash examples/v1/scripts/ncp_dense_9b_longctx/run_sft.sh`
- 256K SFT: `NCP_STAGE=2 ... bash examples/v1/scripts/ncp_dense_9b_longctx/run_sft.sh`

See the example README for required variables and the two-stage `worker.sh`
advanced launcher.

## Validation

See `examples/v1/scripts/ncp_dense_9b_longctx/VALIDATION.md` for the 16× H200 validation report (8K, 64K, 256K SP16/SP8, HF export checks).
