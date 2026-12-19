import torch

from xtuner.v1.model import NCPDense9BTextConfig
from xtuner.v1.module.mtp import MTPConfig


class TestNCPDense9BConfig:
    def test_architecture(self) -> None:
        config = NCPDense9BTextConfig()

        assert config.hidden_size == 4096
        assert config.intermediate_size == 12288
        assert config.num_hidden_layers == 32
        assert config.tie_word_embeddings is False
        assert config.layers_type.count("full_attention") == 8
        assert config.layers_type.count("linear_attention") == 24

    def test_accepts_dense_mtp(self) -> None:
        config = NCPDense9BTextConfig(mtp_config=MTPConfig(num_layers=1))

        assert config.mtp_config is not None
        assert config.mtp_config.num_layers == 1

    def test_builds_dense_mtp_on_meta(self) -> None:
        config = NCPDense9BTextConfig(mtp_config=MTPConfig(num_layers=1, frozen=True), compile_cfg=False)

        with torch.device("meta"):
            model = config.build()

        assert model.mtp_block is not None
        assert len(model.mtp_block.layers) == 1
        assert sum(parameter.numel() for parameter in model.parameters()) == 9_197_093_888

    def test_builds_linear_attention_and_maps_hf_keys(self) -> None:
        config = NCPDense9BTextConfig(compile_cfg=False)

        with torch.device("meta"):
            model = config.build()

        layer_name = "layers.0.self_attn"
        in_proj_key = model.to_hf_key_list(f"{layer_name}.in_proj.weight")
        assert in_proj_key == ["model.layers.0.linear_attn.in_proj.weight"]
        assert model._get_save_dtype(in_proj_key[0], torch.bfloat16) is torch.bfloat16
        for parameter_name in ("A_log", "norm.weight"):
            hf_key = model.to_hf_key_list(f"{layer_name}.{parameter_name}")[0]
            assert model._get_save_dtype(hf_key, torch.bfloat16) is torch.float32
