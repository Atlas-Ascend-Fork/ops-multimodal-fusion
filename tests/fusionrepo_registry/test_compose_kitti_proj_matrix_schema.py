# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ast
import importlib.util
import os
import sys
import types
import unittest


def _load_registered_schemas():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    reg_path = os.path.join(repo_root, "applications", "autonomous_driving", "common", "ops", "operator_registry.py")
    schemas = {}

    class _FakeLibrary:
        def __init__(self, namespace, kind):
            self.namespace = namespace
            self.kind = kind
            self.schemas = schemas

        def define(self, schema):
            name = schema.split("(", 1)[0].strip()
            self.schemas[name] = schema

    torch_mod = types.ModuleType("torch")
    lib_mod = types.ModuleType("torch.library")
    lib_mod.Library = _FakeLibrary
    torch_mod.library = lib_mod

    saved = {k: sys.modules.get(k) for k in ("torch", "torch.library")}
    try:
        sys.modules["torch"] = torch_mod
        sys.modules["torch.library"] = lib_mod
        spec = importlib.util.spec_from_file_location("operator_registry_ut", reg_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return schemas
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _impl_param_names():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    impl_path = os.path.join(
        repo_root,
        "applications",
        "autonomous_driving",
        "common",
        "ops",
        "compose_kitti_proj_matrix.py",
    )
    with open(impl_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=impl_path)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "compose_kitti_proj_matrix":
            return [arg.arg for arg in node.args.args]
    raise AssertionError("compose_kitti_proj_matrix not found")


class TestComposeKittiProjMatrixSchema(unittest.TestCase):
    def test_schema_order_matches_implementation(self):
        schemas = _load_registered_schemas()
        schema = schemas.get("compose_kitti_proj_matrix", "")
        args_part = schema.split("(", 1)[1].split(")", 1)[0]
        schema_names = [item.strip().split()[-1] for item in args_part.split(",")]
        self.assertEqual(schema_names, _impl_param_names())


if __name__ == "__main__":
    unittest.main()
