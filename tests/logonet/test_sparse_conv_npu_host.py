# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr)
        self.shape = self.arr.shape
        self.dtype = self.arr.dtype
        self.device = "cpu"

    def __getitem__(self, idx):
        return _FakeTensor(self.arr[idx.arr if isinstance(idx, _FakeTensor) else idx])

    def __setitem__(self, idx, val):
        key = idx.arr if isinstance(idx, _FakeTensor) else idx
        self.arr[key] = val.arr if isinstance(val, _FakeTensor) else val

    def __lt__(self, other):
        return _FakeTensor(self.arr < (other.arr if isinstance(other, _FakeTensor) else other))

    def __add__(self, other):
        return _FakeTensor(self.arr + (other.arr if isinstance(other, _FakeTensor) else other))

    def __matmul__(self, other):
        return _FakeTensor(self.arr @ other.arr)

    def dim(self):
        return self.arr.ndim

    def item(self):
        return self.arr.item()

    def cpu(self):
        return self

    def numpy(self):
        return self.arr

    def long(self):
        return _FakeTensor(self.arr.astype(np.int64))

    def clone(self):
        return _FakeTensor(self.arr.copy())

    def zero_(self):
        self.arr.fill(0)
        return self

    def clamp(self, **kwargs):
        return _FakeTensor(np.clip(self.arr, kwargs.get("min"), kwargs.get("max")))

    def contiguous(self):
        return _FakeTensor(np.ascontiguousarray(self.arr))

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self.arr, axis=dim))

    def squeeze(self, dim):
        return _FakeTensor(np.squeeze(self.arr, axis=dim))

    def transpose(self, d0, d1):
        return _FakeTensor(np.swapaxes(self.arr, d0, d1))

    def sum(self, dim=0):
        return _FakeTensor(np.sum(self.arr, axis=dim))

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeTensor(self.arr.reshape(*shape))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeTensor(self.arr.reshape(*shape))

    def permute(self, *axes):
        return _FakeTensor(np.transpose(self.arr, axes))

    def t(self):
        return _FakeTensor(self.arr.T)

    def to(self, dtype):
        return _FakeTensor(self.arr.astype(dtype))

    def index_add_(self, dim, index, source):
        np.add.at(self.arr, index.arr.astype(np.int64), source.arr)
        return self

    def index_put_(self, indices, values, accumulate=False):
        idx = tuple(i.arr for i in indices)
        if accumulate:
            np.add.at(self.arr, idx, values.arr)
        else:
            self.arr[idx] = values.arr
        return self


def _pad_nd(x, pad, val=0.0):
    widths = ((0, 0), (pad[0], pad[1])) if len(pad) == 2 else ((pad[2], pad[3]), (pad[0], pad[1]))
    return _FakeTensor(np.pad(x.arr, widths, mode="constant", constant_values=val))


def _make_tensor(data, dtype=None, device=None):
    del device
    return _FakeTensor(np.array(data, dtype=dtype))


def _zeros(shape, device=None, dtype=np.float32):
    del device
    return _FakeTensor(np.zeros(shape, dtype=dtype))


def _empty(*shape, device=None, dtype=np.float32):
    del device
    dims = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return _FakeTensor(np.zeros(dims, dtype=dtype))


def _zeros_like(x):
    return _FakeTensor(np.zeros_like(x.arr))


def _full(shape, val, device=None, dtype=None):
    del device
    return _FakeTensor(np.full(shape, val, dtype=dtype))


def _cat(seq, dim=0):
    return _FakeTensor(np.concatenate([s.arr for s in seq], axis=dim))


def _matmul(a, b):
    return _FakeTensor(a.arr @ b.arr)


def _bmm(a, b):
    return _FakeTensor(np.matmul(a.arr, b.arr))


def _index_select(x, dim, idx):
    return _FakeTensor(np.take(x.arr, idx.arr.astype(np.int64), axis=dim))


def _addmm(bias, a, b):
    return _FakeTensor(bias.arr + (a.arr @ b.arr))


def _rulebook_kernel_enabled():
    return True


def _stub_module(name, is_pkg=False):
    m = types.ModuleType(name)
    if is_pkg:
        m.__path__ = []
    return m


def _build_stubs():
    torch_mod = _stub_module("torch", True)
    torch_mod.Tensor = _FakeTensor
    torch_mod.device = object
    torch_mod.dtype = object
    torch_mod.long = np.int64
    torch_mod.int32 = np.int32
    torch_mod.float16 = np.float16
    torch_mod.float32 = np.float32
    torch_mod.bool = np.bool_
    torch_mod.tensor = _make_tensor
    torch_mod.zeros = _zeros
    torch_mod.empty = _empty
    torch_mod.zeros_like = _zeros_like
    torch_mod.full = _full
    torch_mod.cat = _cat
    torch_mod.mm = _matmul
    torch_mod.matmul = _matmul
    torch_mod.bmm = _bmm
    torch_mod.index_select = _index_select
    torch_mod.constant_pad_nd = _pad_nd
    torch_mod.addmm = _addmm
    torch_nn = _stub_module("torch.nn", True)
    torch_nn.Module = type("_M", (), {})
    torch_nn_f = _stub_module("torch.nn.functional")
    torch_nn.functional = torch_nn_f
    torch_mod.nn = torch_nn
    torch_mod.autograd = types.SimpleNamespace(Function=type("_F", (), {}))

    kb = _stub_module("kernel_bridge")
    kb.rulebook_kernel_enabled = _rulebook_kernel_enabled

    stubs = {
        "torch": torch_mod,
        "torch.nn": torch_nn,
        "torch.nn.functional": torch_nn_f,
        "kernel_bridge": kb,
        "mmcv": _stub_module("mmcv", True),
        "mmcv.ops": _stub_module("mmcv.ops", True),
        "mmcv.ops.sparse_ops": _stub_module("mmcv.ops.sparse_ops"),
        "mmcv.ops.sparse_functional": _stub_module("mmcv.ops.sparse_functional"),
    }
    stubs["mmcv"].ops = stubs["mmcv.ops"]
    return stubs


def _load_sparse_conv_mod():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    target = os.path.join(
        repo_root, "applications", "autonomous_driving", "model", "logonet", "sparse_conv_npu.py"
    )
    stubs = _build_stubs()
    with open(target, "r", encoding="utf-8") as f:
        src = f.read()
    lines = [ln for ln in src.splitlines() if ln.strip() != "apply_sparse_conv_npu()"]
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_py = os.path.join(tmp_dir, "sparse_conv_npu_ut.py")
        with open(tmp_py, "w", encoding="utf-8", newline="\n") as out_f:
            out_f.write("\n".join(lines) + "\n")
        with mock.patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("sparse_conv_npu_ut", tmp_py)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
    mod.KB = stubs["kernel_bridge"]
    mod.torch = stubs["torch"]
    return mod, stubs


class TestSparseConvNpuHost(unittest.TestCase):
    def test_indice_conv_uses_k_tap_not_global_k(self):
        mod, stubs = _load_sparse_conv_mod()
        features = _FakeTensor(np.array([[1.0, 2.0]], dtype=np.float32))
        filters = _FakeTensor(np.arange(18, dtype=np.float32).reshape(1, 3, 3, 2, 1))
        indice_pairs = _FakeTensor(np.zeros((9, 2, 1), dtype=np.int64))
        indice_pair_num = _FakeTensor(np.zeros((9,), dtype=np.int64))
        indice_pair_num.arr[0] = 1
        indice_conv = vars(mod).get("_npu_sparse_indice_conv")
        with mock.patch.dict(sys.modules, stubs):
            out = indice_conv(features, filters, indice_pairs, indice_pair_num, 1)
        expected = features.arr @ filters.arr.reshape(9, 2, 1)[0]
        np.testing.assert_allclose(out.arr, expected)

    def test_indice_conv_backward_uses_k_tap_not_global_k(self):
        mod, _ = _load_sparse_conv_mod()
        features = _FakeTensor(np.array([[1.0, 3.0]], dtype=np.float32))
        filters = _FakeTensor(np.arange(54, dtype=np.float32).reshape(3, 3, 3, 2, 1))
        out_bp = _FakeTensor(np.array([[2.0]], dtype=np.float32))
        indice_pairs = _FakeTensor(np.zeros((27, 2, 1), dtype=np.int64))
        indice_pair_num = _FakeTensor(np.zeros((27,), dtype=np.int64))
        indice_pair_num.arr[1] = 1
        backward_fn = vars(mod).get("_indice_conv_backward_py")
        in_bp, filt_bp = backward_fn(features, filters, out_bp, indice_pairs, indice_pair_num)
        np.testing.assert_allclose(filt_bp.arr.reshape(27, 2, 1)[1], np.array([[2.0], [6.0]]))
        np.testing.assert_allclose(filt_bp.arr.reshape(27, 2, 1)[26], np.zeros((2, 1)))
        np.testing.assert_allclose(in_bp.arr, out_bp.arr @ filters.arr.reshape(27, 2, 1)[1].T)

    def test_grouping_operation_2d_binds_num_samples(self):
        mod, _ = _load_sparse_conv_mod()
        features = _FakeTensor(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        idx = _FakeTensor(np.array([[1, -1, 0]], dtype=np.int64))
        group_fn = vars(mod).get("_grouping_operation_py")
        out = group_fn(features, idx)
        expected = np.array([[[3.0, 1.0, 1.0], [4.0, 2.0, 2.0]]], dtype=np.float32)
        np.testing.assert_allclose(out.arr, expected)

    def test_subm_gemm_transposes_padded_weight(self):
        mod, _ = _load_sparse_conv_mod()
        features = _FakeTensor(np.arange(6, dtype=np.float32).reshape(3, 2))
        ctx = types.SimpleNamespace(features=features, kz=3, ky=3, kx=3)
        self_obj = types.SimpleNamespace(out_channels=5, bias=None)
        weight_flat = _FakeTensor(np.arange(27 * 2 * 5, dtype=np.float32).reshape(27, 2, 5))
        nb = _FakeTensor(np.full((3, 27), -1, dtype=np.int64))
        nb.arr[0, 0] = 0
        nb.arr[1, 13] = 2
        gemm_fn = vars(mod).get("_subm_gemm")
        out = gemm_fn(self_obj, ctx, weight_flat, nb, np.float32)
        self.assertEqual(out.shape, (3, 5))
        np.testing.assert_allclose(out.arr[0], features.arr[0] @ weight_flat.arr[0])
        np.testing.assert_allclose(out.arr[1], features.arr[2] @ weight_flat.arr[13])
        np.testing.assert_allclose(out.arr[2], np.zeros((5,), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
