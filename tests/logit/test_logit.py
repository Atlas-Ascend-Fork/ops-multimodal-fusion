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

if not hasattr(torch.ops.ops_multimodal_fusion, "logit"):
    pytest.skip(
        "ops_multimodal_fusion.logit not registered for current NPU_ARCH; skipping module",
        allow_module_level=True,
    )


def test_logit_interface_exist():
    """Test that the 'ops_multimodal_fusion.logit' operator is registered in torch.ops."""
    assert hasattr(torch.ops.ops_multimodal_fusion, "logit"),\
        "The 'logit' operator is not registered in the 'torch.ops.ops_multimodal_fusion' namespace."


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

DTYPES = [torch.float32, torch.float16]

# eps attribute coverage:
# None disables clamping.
# 1e-6 and 1e-1 exercise narrow and wide margins.
EPS_VALUES = [None, 1e-6, 1e-1]


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU device not found")
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("eps", EPS_VALUES)
def test_logit_operator(shape, dtype, eps):
    """Test the logit operator with and without eps clamping, across shapes/dtypes.

    Uses values in 0 1 clamped to a safe range; the eps 1e-6 configuration
    combined with small entries (e.g. 0.05) exercises the boundary-clamping path.
    """
    a = torch.rand(*shape, dtype=dtype).clamp(min=0.05, max=0.95)

    if eps is not None:
        expected = torch.logit(a, eps=eps)
        result = torch.ops.ops_multimodal_fusion.logit(a.npu(), eps=eps).cpu()
    else:
        expected = torch.logit(a)
        result = torch.ops.ops_multimodal_fusion.logit(a.npu()).cpu()

    assert torch.allclose(result, expected, rtol=1e-2, atol=1e-2),\
        f"Logit failed for shape {shape}, dtype {dtype}, eps {eps}. " \
        f"Max diff: {torch.max(torch.abs(result - expected)):.6f}"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU device not found")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("eps", [None, 0., 1e-6, 0.125, 0.6])
def test_logit_clamp_boundaries(dtype, eps):
    info = torch.finfo(dtype)
    x = torch.tensor([-torch.inf, -info.max, -1., -0., 0., info.tiny * info.eps,
                      0.5, 1., 2., info.max, torch.inf, torch.nan], dtype=dtype)
    actual = torch.ops.ops_multimodal_fusion.logit(x.npu(), eps).cpu()
    expected = torch.logit(x, eps=eps)
    torch.testing.assert_close(actual, expected, rtol=1e-3 if dtype == torch.float16 else 1e-5,
                               atol=0, equal_nan=True)


EMPTY_SHAPES = [(0,), (0, 3)]


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU device not found")
@pytest.mark.parametrize("shape", EMPTY_SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_logit_empty_tensor(shape, dtype):
    """Empty inputs must return an empty tensor instead of dividing by zero."""
    x = torch.empty(shape, dtype=dtype)
    result = torch.ops.ops_multimodal_fusion.logit(x.npu()).cpu()
    assert tuple(result.shape) == shape
    assert result.dtype == dtype
    assert result.numel() == 0


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU device not found")
@pytest.mark.parametrize("dtype", DTYPES)
def test_logit_non_contiguous_view(dtype):
    """Strided views must be materialized before reading the raw data pointer.

    Build the view on the NPU: moving a CPU strided view to NPU materializes a
    contiguous copy, so the non-contiguous layout would never cross the op boundary.
    """
    base = torch.rand(8, 8, dtype=dtype).clamp(min=0.05, max=0.95).npu()
    x = base[:, ::2]
    assert not x.is_contiguous()
    expected = torch.logit(x.cpu())
    result = torch.ops.ops_multimodal_fusion.logit(x).cpu()
    assert torch.allclose(result, expected, rtol=1e-2, atol=1e-2),\
        f"Logit failed for non-contiguous view, dtype {dtype}. " \
        f"Max diff: {torch.max(torch.abs(result - expected)):.6f}"
