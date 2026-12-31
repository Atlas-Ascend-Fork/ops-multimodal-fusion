#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright (c) 2025 Tianjin University Ltd
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import torch
import torch_npu  # noqa: F401
import pytest
import ops_multimodal_fusion  # noqa: F401

if not hasattr(torch.ops.ops_multimodal_fusion, "mul"):
    pytest.skip(
        "ops_multimodal_fusion.mul not registered for current NPU_ARCH; skipping module",
        allow_module_level=True,
    )


def test_mul_interface_exist():
    """Test that the 'ops_multimodal_fusion.mul' operator is registered in torch.ops."""
    assert hasattr(torch.ops.ops_multimodal_fusion, "mul"),\
        "The 'mul' operator is not registered in the 'torch.ops.ops_multimodal_fusion' namespace."


SHAPES = [
    (1,),
    (3,),
    (10,),
    (100,),
    (1024,),
    (10000,),
    (10, 10),
    (32, 32),
    (100, 100),
    (10, 100),
    (100, 10),
    (256, 512),
    (5, 10, 15),
    (16, 32, 64),
    (32, 64, 128),
    (1, 3, 32, 32),
    (4, 3, 64, 64),
    (8, 3, 128, 128),
    (1000, 1000),
    # Large shapes that exceed UB capacity, forcing multi-tile processing
    (100000,),
    (1000000,),
    (2048, 2048),
    (4096, 1024),
    (64, 128, 256),
    (16, 16, 128, 128),
]

DTYPES = [
    torch.float32,
    torch.float16,
    torch.int32,
]


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU device not found")
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mul_operator(shape, dtype):
    """
    Test the mul operator with various shapes and data types.

    Parameters:
        shape: Tensor shape
        dtype: Data type
    """
    is_int = dtype in [torch.int32]
    if is_int:
        left = torch.randint(-100, 100, shape, dtype=dtype)
        right = torch.randint(-100, 100, shape, dtype=dtype)
    else:
        left = torch.randn(*shape, dtype=dtype)
        right = torch.randn(*shape, dtype=dtype)

    ref = left * right
    out = torch.ops.ops_multimodal_fusion.mul(left.npu(), right.npu()).cpu()

    if is_int:
        assert torch.equal(out, ref), f"{shape} {dtype}: {out} != {ref}"
    else:
        err = torch.abs(out - ref)
        assert torch.allclose(out, ref, rtol=1e-4, atol=1e-4), (
            f"{shape} {dtype} max diff {torch.max(err):.6f}"
        )


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU device not found")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_mul_non_contiguous_input(dtype):
    """非连续输入：取 data_ptr 前必须先转连续，结果与连续参考一致。"""
    a = torch.randn(32, 64, dtype=dtype).t()
    b = torch.randn(32, 64, dtype=dtype).t()
    assert not a.is_contiguous()
    assert not b.is_contiguous()

    expected = a * b
    result = torch.ops.ops_multimodal_fusion.mul(a.npu(), b.npu()).cpu()

    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-4), (
        f"non-contiguous Mul mismatch: max diff "
        f"{torch.max(torch.abs(result - expected)):.6f}"
    )


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU device not found")
def test_mul_empty_input():
    """空张量直接返回同形状空结果，不进入 tiling/内核。"""
    a = torch.empty(0, dtype=torch.float32)
    b = torch.empty(0, dtype=torch.float32)
    result = torch.ops.ops_multimodal_fusion.mul(a.npu(), b.npu()).cpu()

    assert result.shape == a.shape
    assert result.numel() == 0
