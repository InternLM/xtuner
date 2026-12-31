# Copyright (c) OpenMMLab. All rights reserved.
"""Decoding of the released DeepSeek-V4.1 weight formats: FP8 blocks, packed
FP4 and FP8 rows.

TestDequantizeReleasedWeight
    test_fp8_blocks_cover_32_by_32_and_a_partial_edge                FP8 32x32 块尺度覆盖边界且不额外舍入
    test_fp8_rows_cover_32_columns                                   行级 32 列尺度的 FP8 解码
    test_packed_fp4_keeps_the_even_column_in_the_low_nibble           打包 FP4 低半字节为偶数列且负零归零
    test_packed_fp4_uses_one_scale_per_row_and_32_columns             打包 FP4 每行每 32 列一个尺度
    test_decoding_runs_in_row_slices                                 超长行分片解码与非整块尾片一致
    test_scales_must_cover_the_blocks_of_the_weight                  尺度块数或维度不匹配时报错
    test_the_scales_live_on_the_weight_s_device_and_in_a_floating_dtype  尺度须同设备且为浮点类型
    test_a_weight_without_columns_decodes_to_nothing                 零列权重解码为空矩阵
"""

import pytest
import torch

from xtuner.v1.module.decoder_layer.deepseek_v41.weight_dequant import dequantize_released_weight


FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def e8m0(exponents):
    """Build E8M0 scales, which are powers of two, from their exponents."""
    return (exponents + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


def expand_scales(scale, rows, columns, row_block):
    """Grow a scale grid to one scale per matrix element."""
    return scale.float().repeat_interleave(row_block, 0).repeat_interleave(32, 1)[:rows, :columns]


class TestDequantizeReleasedWeight:
    """发布版权重解码公开行为：块/行尺度、FP4 半字节顺序、分片与输入校验。"""

    def test_fp8_blocks_cover_32_by_32_and_a_partial_edge(self):
        # 验证 32x32 块尺度含非整边界时解码精确到 BF16/FP32 且形状正确
        torch.manual_seed(0)
        rows, columns = 70, 96
        weight = (torch.randn(rows, columns) * 8).to(torch.float8_e4m3fn)
        scale = e8m0(torch.randint(-6, 3, (3, 3)))
        decoded = dequantize_released_weight(weight, scale)
        assert decoded.dtype == torch.bfloat16 and decoded.shape == (rows, columns)
        expected = weight.float() * expand_scales(scale, rows, columns, 32)
        torch.testing.assert_close(decoded.float(), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            dequantize_released_weight(weight, scale, dtype=torch.float32), expected, rtol=0, atol=0
        )

    def test_fp8_rows_cover_32_columns(self):
        # 验证 rowwise=True 时每行每 32 列一个尺度
        torch.manual_seed(0)
        rows, columns = 5, 40
        weight = (torch.randn(rows, columns) * 8).to(torch.float8_e4m3fn)
        scale = e8m0(torch.randint(-6, 3, (rows, 2)))
        decoded = dequantize_released_weight(weight, scale, rowwise=True)
        expected = weight.float() * expand_scales(scale, rows, columns, 1)
        torch.testing.assert_close(decoded.float(), expected, rtol=0, atol=0)

    def test_packed_fp4_keeps_the_even_column_in_the_low_nibble(self):
        # Byte i carries code i in its low nibble and code i + 8 in its high nibble.
        # 验证低半字节对应偶数列、高半字节对应奇数列，code 8 解码为正零
        codes = torch.arange(8)
        weight = (codes | ((codes + 8) << 4)).to(torch.uint8).view(1, 8).view(torch.int8)
        scale = e8m0(torch.zeros(1, 1, dtype=torch.int64))
        decoded = dequantize_released_weight(weight, scale, dtype=torch.float32)
        assert decoded.shape == (1, 16)
        positive, negative = torch.tensor(FP4_VALUES[:8]), torch.tensor(FP4_VALUES[8:])
        assert decoded[0].tolist() == torch.stack((positive, negative), dim=-1).flatten().tolist()
        assert float(decoded[0, 1]) == 0.0 and not bool(torch.signbit(decoded[0, 1]))

    def test_packed_fp4_uses_one_scale_per_row_and_32_columns(self):
        # 验证打包 FP4 自动采用每行 32 列的尺度布局
        torch.manual_seed(0)
        rows, columns = 9, 100
        codes = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8)
        weight = codes.view(torch.int8)
        scale = e8m0(torch.randint(-20, 3, (rows, 4)))
        decoded = dequantize_released_weight(weight, scale)
        values = torch.tensor(FP4_VALUES)
        even, odd = values[(codes & 15).long()], values[(codes >> 4).long()]
        expected = torch.stack((even, odd), dim=-1).flatten(1) * expand_scales(scale, rows, columns, 1)
        torch.testing.assert_close(decoded.float(), expected, rtol=0, atol=0)

    def test_decoding_runs_in_row_slices(self):
        # 验证超过单次临时缓冲上限的超长权重分行切片后结果仍精确
        torch.manual_seed(0)
        rows, columns = 1_000_003, 8
        weight = (torch.randn(rows, columns) * 8).to(torch.float8_e4m3fn)
        scale = e8m0(torch.randint(-3, 3, ((rows + 31) // 32, 1)))
        decoded = dequantize_released_weight(weight, scale, dtype=torch.float32)
        rows_per_block = torch.arange(rows) // 32
        expected = weight.float() * scale.float()[rows_per_block]
        torch.testing.assert_close(decoded, expected, rtol=0, atol=0)

    def test_scales_must_cover_the_blocks_of_the_weight(self):
        # 验证尺度网格尺寸不足、非 2D 输入或非 FP8/打包 FP4 类型分别抛出 ValueError/TypeError
        weight = torch.zeros(40, 64).to(torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="does not cover"):
            dequantize_released_weight(weight, e8m0(torch.zeros(1, 2, dtype=torch.int64)))
        with pytest.raises(ValueError, match="does not cover"):
            dequantize_released_weight(weight, e8m0(torch.zeros(2, 2, dtype=torch.int64)), rowwise=True)
        with pytest.raises(ValueError, match="must be 2-D"):
            dequantize_released_weight(weight[0], e8m0(torch.zeros(1, dtype=torch.int64)))
        with pytest.raises(TypeError, match="float8_e4m3fn"):
            dequantize_released_weight(torch.zeros(40, 64), e8m0(torch.zeros(2, 2, dtype=torch.int64)))

    def test_the_scales_live_on_the_weight_s_device_and_in_a_floating_dtype(self):
        # 验证尺度与权重跨设备或尺度为非浮点 dtype 时拒绝解码
        weight = torch.zeros(4, 64).to(torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="live on"):
            dequantize_released_weight(weight, e8m0(torch.zeros(1, 2)).to("meta"))
        with pytest.raises(TypeError, match="floating point"):
            dequantize_released_weight(weight, torch.zeros(1, 2, dtype=torch.uint8))

    def test_a_weight_without_columns_decodes_to_nothing(self):
        # 验证 0 列权重直接返回同设备目标 dtype 的空矩阵
        weight = torch.zeros(4, 0).to(torch.float8_e4m3fn)
        decoded = dequantize_released_weight(weight, torch.zeros(1, 0))
        assert decoded.shape == (4, 0) and decoded.dtype == torch.bfloat16
