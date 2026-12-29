# PD aux 单发送者（默认关闭）验证记录

> 按 [validation-record](../templates/validation-record.md) 模板填写，仅保留本次适用项。未执行项标 `pending` 并写明解除条件，不用历史结果代替本次通过。

## 1. 接受配置与环境身份

| 项 | 本次值 |
|---|---|
| 日期 / 执行人 / 能力与需求 ID | 2026-12-08 / — / `pd-aux-single-sender` |
| official / plugin 路径、branch、SHA、dirty | plugin: `HYGON-AI/sglang-plugin-das` @ `696cc71`，branch `feat/pd-aux-single-sender`；official: sglang v0.5.23 |
| adapter | 未使用（本能力不依赖 adapter） |
| checkpoint / 模型 | GLM-5.2-Channel-INT4-w4a8、DeepSeek-V4.1（历史 e2e 数据来源，见 §4 未覆盖项） |
| 物理设备 | HCU 8 卡；prefill tp8 + attn-cp8，decode dp8/ep8 |
| 证据目录 | 本文件；单测与 L0 输出见 §4 |

## 2. 调用链和所有权

| 目标 / 阶段 | 实现与实际文件 | caller / consumer | 参数、返回 | 状态写入 | 停用后的有效基线 |
|---|---|---|---|---|---|
| `MooncakeKVManager.send_aux` | AROUND hook，`hcu_sglang/disagg/aux_single_sender.py` | `transfer_worker`（`is_last_chunk` 分支） | `(self, req, prefill_aux_index, dst_aux_ptrs)`；返回 0 表示成功，与上游 `_transfer_data` 一致 | 非 0 号 CP rank 直接返回 0，不构造 `transfer_blocks` | `SGLANG_HCU_PD_AUX_SINGLE_SENDER` 未设或为 0 时原样调用 `original_fn`，即上游「每个 CP rank 各写一遍」 |

判据复用 `_should_skip_cp_replicated_state_transfer()`（plugin 已 REPLACE，含 `hcu_kda_state_sharded` 例外，并叠加上游的 layer-split / cp-tp 共享 / page-sharded KV 条件）。

## 3. 假设、反例与修复

| 假设或分叉 | 证据 | 修复前行为 | 最小变更 | 修复后断言 |
|---|---|---|---|---|
| CP 下各 rank 的 aux 内容一致，重复写只是副本 | 上游 `_should_skip_cp_replicated_state_transfer` docstring 对 state 给出同一结论；GLM-5.2 trace 中 8 个 rank 的 10 个字段 dst 地址完全一致 | 8 个 rank × 10 个 block = 80 条 WRITE 打向同一 slot，多个 DMA 引擎竞争同一 cacheline | 新增 1 个 AROUND hook（约 40 行，含 docstring） | 仅 rank 0 发送；其余返回 0，D 侧 `expected_response_num` 计数不变 |

已知反例边界（已由判据排除，不做额外实现）：layer-split 的 DSA indexer state、`cp_tp_group_sharing`、`kv_shard_size > 1`、`hcu_kda_state_sharded`。

## 4. 分层与形态矩阵

| 需求 / lane | 必测与理由 | 命令 | 断言 | 状态 | 证据 |
|---|---|---|---|---|---|
| 接线：注册可达 | 新能力必须顶层可达 | `python3 -m unittest tests.test_aux_single_sender -v` | 5 个用例覆盖：默认关闭、rank≠0 跳过、rank0 保留、TCP 路径不跳过、无判据对象回退 | passed | 5 tests OK |
| 结构门禁 | 仓库强制 | `python3 ci/l0_gate.py` | `status: passed`，1091 个 py 文件 | passed | `{"status":"passed","python_files":1091}` |
| Hook 应用 | 目标解析与 `_patched` | 需真实 sglang 环境（容器） | `MooncakeKVManager.send_aux in HookRegistry._patched` | pending | 解除条件：在装有 v0.5.23 的 HCU 容器内启动一次服务 |
| 真实写者计数 | 证明实际分支命中 | 开 PD_AUX trace 跑 CP8 单请求 | 同一 room 只有 `p_cp=0` 的 10 条 WRITE | pending | 解除条件同上 |
| 精度复验 | 关闭/开启两轮对照 | GSM8K 1319 题 × 2 | 差异在噪声内 | pending | 历史数据来自直接改源码的临时补丁（96.66% → 96.89%，逐题 98.94% 一致），需在本 hook 形态下重跑 |
| 性能复验 | 9 组负载对照 | 3 case × 并发 1/4/8 | 吞吐差异 ±5% 内 | pending | 历史数据同上（均值 −0.9%），需在本 hook 形态下重跑 |

## 5. 服务运行与响应

not-applicable：本次为插件层改动，未启动服务。e2e 见 §4 pending 项。

## 6. 未覆盖与后续

- 默认关闭，需要显式 `SGLANG_HCU_PD_AUX_SINGLE_SENDER=1`；合入后由使用方按模型/拓扑逐步开启。
- `send_aux_tcp` 路径不跳过（TCP 模式下 aux 是逐 rank 消息，语义不同）。
- 真实服务的写者计数、精度、性能三项待补，解除条件已写在 §4。
