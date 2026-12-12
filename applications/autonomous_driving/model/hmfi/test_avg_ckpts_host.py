# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only checkpoint averaging regression tests."""

import subprocess
import sys
from pathlib import Path

import torch


SCRIPT = Path(__file__).with_name("avg_ckpts.py")


def average(tmp_path, values):
    inputs = []
    for i, value in enumerate(values):
        path = tmp_path / f"epoch_{i}.pth"
        torch.save(
            {
                "state_dict": {
                    "weight": torch.tensor([2.0 + 2 * i]),
                    "num_batches_tracked": torch.tensor(value, dtype=torch.int64),
                }
            },
            path,
        )
        inputs.append(str(path))
    output = tmp_path / "average.pth"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(output), *inputs], capture_output=True, text=True, check=False
    )
    return result, output


def test_integer_buffer_keeps_dtype_and_exact_large_value(tmp_path):
    value = 2**24 + 1
    result, output = average(tmp_path, [value, value])
    assert result.returncode == 0, result.stderr
    state = torch.load(output, map_location="cpu", weights_only=True)["state_dict"]
    assert state["num_batches_tracked"].dtype == torch.int64
    assert state["num_batches_tracked"].item() == value
    assert state["weight"].item() == 3.0


def test_different_integer_buffers_are_not_averaged(tmp_path):
    result, output = average(tmp_path, [1, 2])
    assert result.returncode != 0
    assert "non-floating buffer" in result.stderr
    assert not output.exists()
