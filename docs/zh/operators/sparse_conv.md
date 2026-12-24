# sparse_conv 算子族

Ascend NPU (dav-3510/arch35) 稀疏卷积 kernel, 覆盖 LoGoNet/PV-RCNN 前向所需
子集, 语义与 MMCV/spconv 前向在支持的配置下对齐。
**非完整 CUDA spconv 等价实现** — 能力边界见下表。

## 能力边界

| 能力 | 支持 |
|------|------|
| SubMConv3d 3×3×3 | ✅ |
| Regular SparseConv3d (stride/pad/bias) | ✅ |
| k=(3,1,1) 等非对称核 (kvol≤343) | ✅ |
| kvol>343 (大于 7×7×7) | ❌ 显式 CHECK |
| SubM 偶数 kernel size (SubM 要求 kz/kh/kw 均为奇数) | ❌ 显式 CHECK |
| dilation > 1 (dl0/dl1/dl2 ≥ 1) | ✅ (SubM 路径有 dilation=2 黑盒对拍) |
| groups > 1 / Inverse / transposed / MaxPool | ❌ |
| MMCV indice_pairs ABI / indice_key 完整语义 | ❌ (上层等价缓存) |
| 通用 stream-safe 生命周期 | ⚠️ keepAlive 工程方案 |

## 算子清单

| 算子 | 对标 | 说明 |
|------|------|------|
| `subm_rulebook` | SubMConv3d RuleBook 查询 | hash 表 + 27 邻居 (v2 UB 批量写) |
| `reg_rulebook` | SparseConv3d 输出索引 | stride/pad 通用 (v2 批量流水) |
| `sparse_conv_subm` | SubMConv3d 组合入口 | rulebook+gather+GEMM 单次 dispatch (GEMM 在 host 内以 at::matmul 于 fp16 计算域完成) |
| `sparse_conv_reg` | SparseConv3d 组合入口 | stride/pad/bias 通用 |
| `sparse_conv_reg_dbg` | 调试入口 | 同 sparse_conv_reg, 额外返回 5 个中间量 |

## 端到端 (LoGoNet KITTI 全量 3769 帧)

- 复合编排: 55ms/帧, 3D AP11@0.50 = 85.16/78.73/73.61
- 12 层稀疏卷积: 21020→13310μs (RuleBook 跨层缓存 + int32 hash + addmm + 奇偶分组)

## 使用约束

- subm_rulebook: hash 表 int32 由 host zeros+scatter (row+1, 0=空)
- sparse_conv_subm: weight 传 (kvol, C_in, C_out); K=kvol*C_in 与 N 的 16 对齐 pad 由 op 内部完成, 计算域固定 fp16
- sparse_conv_reg: weight 传 (kvol, C_in, C_out), tap 序 k=kd*(kh*kw)+khh*kw+kww; 计算域随 features dtype, 无 16 对齐 pad
- features 传 fp32 或 fp16, 输出与 features 同 dtype
- reg_rulebook: stride=2 场景验证; 通用 stride 建议复合路径
