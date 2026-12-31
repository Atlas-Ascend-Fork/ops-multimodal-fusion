# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import itertools
import os
import sys
import types
import unittest

import numpy as np


def _is_tensor(x):
    del x
    return False


def _load_kitti_writer():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    stub_dir = os.path.join(repo_root, "applications", "autonomous_driving", "common", "pcdet_stub")
    target = os.path.join(repo_root, "applications", "autonomous_driving", "common", "kitti_writer.py")
    torch_mod = types.ModuleType("torch")
    torch_mod.is_tensor = _is_tensor
    saved_torch = sys.modules.get("torch")
    sys.path.insert(0, stub_dir)
    try:
        sys.modules["torch"] = torch_mod
        spec = importlib.util.spec_from_file_location("kitti_writer_ut", target)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if stub_dir in sys.path:
            sys.path.remove(stub_dir)
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch


def _make_calib(kw):
    p2 = np.array([[700.0, 0.0, 600.0, 0.0], [0.0, 700.0, 180.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    tr = np.hstack([np.eye(3, dtype=np.float32), np.zeros((3, 1), dtype=np.float32)])
    return kw.CalibAdapter({"P2": p2, "R0_rect": np.eye(3, dtype=np.float32), "Tr_velo_to_cam": tr})


class TestProjectBoxToImage(unittest.TestCase):
    def test_uses_rect_to_img_and_kitti_height_width_axes(self):
        kw = _load_kitti_writer()
        calib = _make_calib(kw)
        got = kw.project_box_to_image([0.0, 1.5, 10.0, 4.0, 1.8, 1.6, 0.0], calib)
        corners = np.array(
            list(itertools.product((-2.0, 2.0), (-0.1, 1.5), (9.1, 10.9))),
            dtype=np.float32,
        )
        pts_img, _ = calib.rect_to_img(corners)
        expected = [pts_img[:, 0].min(), pts_img[:, 1].min(), pts_img[:, 0].max(), pts_img[:, 1].max()]
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-4)

    def test_rotated_box_matches_box_utils_corners(self):
        kw = _load_kitti_writer()
        calib = _make_calib(kw)
        got = kw.project_box_to_image([1.0, 1.5, 12.0, 4.2, 1.9, 1.5, 0.35], calib)
        boxes = np.array([[1.0, 1.5, 12.0, 4.2, 1.5, 1.9, 0.35]], dtype=np.float32)
        expected = kw.boxes3d_kitti_camera_to_imageboxes(boxes, calib)[0]
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
