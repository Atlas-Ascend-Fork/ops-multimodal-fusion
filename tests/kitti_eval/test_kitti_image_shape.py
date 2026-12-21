#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side regression for KITTI image_shape metadata (issue #63)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mmengine")
pytest.importorskip("skimage")
pytest.importorskip("PIL")

_REPO = Path(__file__).resolve().parents[2]
_MOD_PATH = (_REPO / "applications" / "autonomous_driving" / "common"
             / "kitti_eval" / "kitti_data_utils.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("kitti_data_utils_probe", _MOD_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("relative_path", [True, False])
@pytest.mark.parametrize("size", [(320, 240), (1242, 375)])
def test_kitti_image_shape_reads_actual_image(tmp_path, training, relative_path, size):
    from PIL import Image

    img_dir = tmp_path / ("training" if training else "testing") / "image_2"
    img_dir.mkdir(parents=True)
    width, height = size
    Image.new("RGB", (width, height)).save(img_dir / "000000.png")

    module = _load_module()
    infos = module.get_kitti_image_info(
        str(tmp_path), training=training, label_info=False, velodyne=False,
        calib=False, image_ids=[0], relative_path=relative_path,
        with_imageshape=True, num_worker=1)

    assert len(infos) == 1
    shape = infos[0]["image"]["image_shape"]
    assert shape.dtype == np.int32
    assert shape.tolist() == [height, width]


def test_kitti_imageshape_disabled_needs_no_image(tmp_path):
    module = _load_module()
    infos = module.get_kitti_image_info(
        str(tmp_path), training=True, label_info=False, velodyne=False,
        calib=False, image_ids=[0], relative_path=True,
        with_imageshape=False, num_worker=1)
    assert len(infos) == 1
    assert "image_shape" not in infos[0]["image"]
