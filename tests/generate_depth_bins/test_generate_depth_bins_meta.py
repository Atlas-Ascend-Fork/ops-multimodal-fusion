# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Meta shape-inference guard tests for generate_depth_bins."""

import sys
from pathlib import Path

import pytest
import torch

_COMMON_DIR = (
    Path(__file__).resolve().parents[2]
    / "applications"
    / "autonomous_driving"
    / "common"
)
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))

# Imports the package through sys.modules so the fusionrepo schema/impls are
# registered exactly once per pytest process, matching other operator tests.
import ops  # noqa: E402,F401

_OP = torch.ops.fusionrepo.generate_depth_bins


def _call(depth_range, num_bins, mode):
    return _OP(depth_range, int(num_bins), int(mode), 0.0, 0.0)


def test_meta_sliding_mode_raises_not_implemented():
    depth_range = torch.tensor([0.0, 80.0], dtype=torch.float32, device="meta")
    with pytest.raises(NotImplementedError, match="SLIDING"):
        _call(depth_range, 8, 2)


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("num_bins", [0, -1])
def test_meta_non_positive_num_bins_raises(mode, num_bins):
    depth_range = torch.tensor([0.0, 80.0], dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="num_bins must be positive"):
        _call(depth_range, num_bins, mode)


@pytest.mark.parametrize("mode", [3, -1, 99])
def test_meta_invalid_mode_raises(mode):
    depth_range = torch.tensor([0.0, 80.0], dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="Unsupported depth binning mode"):
        _call(depth_range, 8, mode)


@pytest.mark.parametrize("mode", [0, 1])
def test_meta_ud_lid_returns_requested_shape(mode):
    depth_range = torch.tensor([0.0, 80.0], dtype=torch.float32, device="meta")
    result = _call(depth_range, 8, mode)
    assert result.device.type == "meta"
    assert tuple(result.shape) == (8,)
