# CI 与质量门禁：方法工具与当前运行时

> **本文用途**：给出当前可执行的检查命令、它们能证明的范围、失败处理方式，以及未来运行时和跨仓组合的门禁规划。验收断言见 [验证手册](validation.md)，提交清单见 [协作流程](contributing.md)。

## 1. 当前已实现的检查

Python 3.10+，仓库根目录执行：

```bash
python3 ci/l0_gate.py
python3 -m unittest discover -s tests -v
```

| 检查 | 实际覆盖 | 不覆盖 |
|---|---|---|
| L0 Python | 仓库 Python AST 语法，不导入运行时 | 运行语义、外部依赖或数值结果 |
| L0 Skill | 名称/描述、名称与目录一致、agents prompt 与资源文件链接 | 完整 YAML 语义或 Agent 行为质量 |
| L0 文档 | Markdown 相对文件链接存在性 | 锚点有效性、HTML 链接、Mermaid 渲染或可读性 |
| L0 阶段边界 | 校验 hcu_sglang/pyproject 布局、禁止旧根包与全局启动文件、检查旧 namespace import | 所有可能包名的通用业务代码检测 |
| unittest | 隔离 Git fixture、loader 与确定性响应验收工具契约 | 外部 plugin 的模型与 GPU 可用性 |

新增文档除执行 L0 外，还要人工/工具核对标题锚点、图文、HTML 导览和当前/规划标注。修改 Skill 后使用维护环境的 Skill validator 核对 frontmatter 与元信息；这些额外工具不成为本库的运行依赖。

### `tests/runtime/` 脚本的调用方式

上面两条命令按默认文件名模式只收集 `test*.py`。`tests/runtime/` 下这样的文件有 31 个，其余 272 个不在其内，要按下表逐个处理（截至 2026-12-12）。调用方式按文件自身判断，不维护名单；工作目录是仓库根，运行环境按 [安装与启用](installation.md) 准备。

| 形态 | 判断方法 | 调用 |
|---|---|---|
| 带入口 | 文件里有 `if __name__ == '__main__'`（236 个） | `python3 tests/runtime/<脚本>.py` |
| pytest 式 | 没有入口，文件里有 `import pytest`、`def test_*` 或 `class Test*`（27 个） | `python3 -m pytest -q tests/runtime/<脚本>.py` |
| 辅助模块 | 既没有入口也没有用例（9 个） | 不单独运行，被其它脚本导入 |

GPU 用例有的要显式打开：37 个脚本（`*_gpu.py` 的 57 个里有 19 个）读 `HCU_PLUGIN_RUN_GPU_TESTS`，不设为 `1` 时这部分 GPU 用例整类跳过，摘要里的 skipped 不代表跑过。

**单机可跑、但不能当普通脚本直接调用的 17 个。** 直接调用会缺参数退出、因 world size 不对失败，或因开关没开而失败、跳过：

| 脚本 | 调用方式 |
|---|---|
| `expert_recording_gloo.py` | `torchrun --nproc-per-node=<2 或 8> tests/runtime/expert_recording_gloo.py --output-dir <新目录>`；`--backend` 取 `gloo`（默认，CPU）或 `nccl`（每个 rank 一张卡） |
| `graph_setup_gloo.py` | `torchrun --nproc-per-node=4 tests/runtime/graph_setup_gloo.py --output-dir <新目录>` |
| `prefill_sync_gloo.py` | `torchrun --nproc-per-node=4 tests/runtime/prefill_sync_gloo.py --output-dir <新目录>` |
| `bootstrap_vote.py` | `python3 tests/runtime/bootstrap_vote.py <新目录>`（脚本自己起 4 个 gloo 进程） |
| `pd_hidden_capture_consensus.py` | `python3 tests/runtime/pd_hidden_capture_consensus.py <新目录> <仓库根>/hcu_sglang/disagg/hidden_capture_consensus.py`（自己起 2 个 gloo 进程） |
| `dense_mqa_output_dispatch.py` | `python3 tests/runtime/dense_mqa_output_dispatch.py <backend 源文件> <输出 json>`，源文件里含 `_hcu_dense_fp4_mqa_logits` |
| `dense_mqa_output_native.py` | `python3 tests/runtime/dense_mqa_output_native.py <仓库根> <输出 json>` |
| `qwen4_verify_pages_gpu.py` | `python3 tests/runtime/qwen4_verify_pages_gpu.py --output <json>` |
| `qwen4_decode_grid_verify.py` | `python3 tests/runtime/qwen4_decode_grid_verify.py --suite <smoke、graph、chain 或 full> --output <json>` |
| `compressed_fp8.py`、`compressed_fp8_gpu.py`、`minimax_fused_qkv_gpu.py`、`minimax_speculative_gpu.py` | `SGLANG_USE_LIGHTOP_CHANNEL_FP8=1`（默认关）；`minimax_speculative_gpu.py` 另需 `HCU_PLUGIN_RUN_GPU_TESTS=1` |
| `current_linear_gpu.py` | `SGLANG_USE_LEGACY_FUSED_RMS_QUANT=1`（默认关，`hcu_sglang/layers/current_linear.py` 在导入时读） |
| `minimax_prefill_indexer_gpu.py`、`minimax_fp8_gpu.py` | `HCU_PLUGIN_RUN_GPU_TESTS=1 HCU_M3_REFERENCE=<含 python/sglang/kernels/ops/attention/minimax_sparse/ 的 sglang 源码树根>` |
| `jit_overlay_contract.py` | `SGLANG_HCU_JIT_OVERLAY=1`（默认关） |

**opt-in 的 12 个。** 缺下表的条件跑不了，逐脚本回归默认不含这一组；需要时按条件单独跑，缺条件的轮次按第 4 节记 pending 并写明解除条件：

| 脚本 | 需要的条件 |
|---|---|
| `logits_gather_gpu.py` | 8 张卡：`HCU_PLUGIN_RUN_GPU_TESTS=1 HCU_PLUGIN_TEST_OUTPUT_DIR=<新目录> torchrun --nproc-per-node=8 tests/runtime/logits_gather_gpu.py` |
| `norm_collectives_gpu.py` | 8 张卡：`torchrun --nproc-per-node=8 tests/runtime/norm_collectives_gpu.py`（脚本断言 world size 为 8） |
| `qwen_tp2_gluon_quant_gpu.py` | 2 张卡：`torchrun --standalone --nproc-per-node=2 tests/runtime/qwen_tp2_gluon_quant_gpu.py`（gloo 进程组之外另建一个 nccl 组） |
| `qwen4_gate8_graph.py` | `torchrun --nproc-per-node=<N>`，每个 rank 一张卡；用的是 `hcu_sglang/kernels/communication/qwen4_hc/gfx936/` 下的集合通信内核 |
| `dsv41_encoder_cpu.py` | `SGLANG_ENCODER_OFFICIAL_ROOT=<DSV4.1 官方源码树根>`（脚本读其下的 `python/sglang/srt`） |
| `dsv41_epd_cpu.py`、`prefill_swa_checkpoint_cpu.py` | `SGLANG_EPD_OFFICIAL_ROOT=<DSV4.1 官方源码树根>` |
| `dsv41_mhc_lifecycle_cpu.py` | `SGLANG_MHC_OFFICIAL_ROOT=<DSV4.1 官方源码树根>` |
| `rust_events_native.py` | `--config <json>`（文件里的 `env` 键是环境变量表）加 `--output <路径>`；配置样例仓内没有 |
| `window_tree_rust.py` | `--config <json>` 加 `--output <路径>`；配置样例仓内没有 |
| `sparse_prefill_query_capacity.py` | 三个位置参数 `<被测源码根> <mode> <输出 json>` |
| `distributed_backend.py` | 与运行组合相关：`test_child_process_inherits_backend_without_importing_torch`（`:83`）断言子进程导入 `hcu_sglang.config` 时不带起 torch，adapter 激活时不成立（2026-12-11 在「官方 + adapter + plugin」组合下实测 13 项里红这 1 项） |

## 2. 自动化接入现状

GitHub Actions 已配置以下 workflow（配置文件存在不等于真实触发已验证）：

| 文件 | 触发 | 内容 | 依赖 |
|---|---|---|---|
| [.github/workflows/quality-gate.yml](../.github/workflows/quality-gate.yml) | PR | 复用 `HYGON-AI/quality-gate` 的 PR 门禁 | 组织复用 workflow |
| [.github/workflows/nightly-wheel.yml](../.github/workflows/nightly-wheel.yml) | push `release/**` / 手动 dispatch（无 `ref` 输入） | [packaging/build.sh](../packaging/build.sh) 构建 wheel；push 时经 CIUpload 上传 `das_nightly/dtk2610`，dispatch 只保留 artifact | 自托管 runner `hygon-build`、`vars.HARBOR_SITE`、`vars.PYPI_URL`、`secrets.PYPI_PASSWORD` |

nightly 在构建期把版本打成 `<pyproject 版本>+hcu.<YYMMDDHHMM>.g<commit6>`，产物即最终包，不做上传后改写。push `release/**` 时构建并上传 `das_nightly/dtk2610`；`main` 是开发线，不再触发打包（push 事件执行被推分支上的 workflow 文件）。手动 dispatch 没有 `ref` 输入，只按默认 checkout 构建发起运行所在分支的 HEAD，不能指定分支、tag 或 commit，版本戳里的 `g<commit6>` 与实际产物同源。[.workflow/l0-gate.yml](../.workflow/l0-gate.yml) 仍只是 runner-neutral 命令配方，nightly 不执行 L0 与单测；workflow 生效前需完成一次真实 push 触发核对并记录结果。

## 3. 验证分层与运行时门禁规划

| 层 | 内容 | 环境依赖 | 责任归属（红了怪谁） | 当前状态 |
|---|---|---|---|---|
| L0 | 纯 CPU 结构/合约单测：AST、Skill/资源、链接、阶段边界、工具契约 | 无 GPU、无 sglang | 本仓结构 | 已实现（`ci/l0_gate.py` + unittest discover） |
| L1 | vendor 算子库准入单测：直调 lightop/aiter 等内部算子库**原生 API** 的数值与支持面准入 | GPU（或 mock），无 sglang 树 | 算子库/准入清单 | 规划；散见 adapter 仓 tests/kernels 的对拍资产待按边界收编 |
| L1.5 | 对应 sglang 版本的 layer 层单测：tiny Engine model smoke（5 家族 × eager/graph）+ 官方 `test/registered` 选测；adapter 格与 adapter+plugin 格复用同一清单，nodeid 级 diff | GPU + sglang 树（+adapter） | sglang 集成；叠加差异归 plugin | 工具已备（adapter 仓 `tools/l15_model_smoke`，三树 adapter 格全绿）；adapter+plugin 格接入中 |
| L1.6 | plugin 补充的 layer 层单测：特有模型 tiny 家族（bailing/dspark/hunyuan/glm4_moe/minimax_m2/qwen3_5）、layer hook 直调断言 | GPU + sglang 树 + adapter + plugin | plugin | 规划；雏形为 `tests/runtime/` 单点，待正名收编（vendor 原生 API 直调的归 L1） |
| L2 | 端到端模型单测：真实权重、请求/服务、gsm8k 数值、serving 冒烟 | GPU + 权重 + 组合部署 | 部署组合整体 | 按需执行（gsm8k 工具已有） |

边界口径与放行顺序：

- **L1/L1.5 按「被测对象归属」划**：测 vendor 库原生 API → L1；测 sglang 封装后的算子路径（会被 adapter seam 替换）→ L1.5。
- **L1.6 与 L1.5 平行**（同层深度的 plugin 专属补充），不是更深；编号不表示深度递进。
- **放行顺序**：adapter 格 L1.5 绿 → adapter+plugin 格 L1.5 diff 干净 → L1.6 绿 → L2；每级失败定位到唯一责任仓，不得假定任何两个最新 HEAD 兼容。
- 「官方 + plugin（无 adapter）」不是验收组合，仅诊断（见 [governance](governance.md#3-组合验证矩阵)）；L2 天然只有组合格。

首次引入 `pyproject.toml` 或运行时目录时，要先更新 [架构阶段](architecture.md#4-未来运行时目录规划)、L0 的当前排除约束与相应测试。不能只删除禁止规则而不增加运行时质量约束。

## 4. 失败与缺失条件的处理

| 情况 | 处理方式 |
|---|---|
| L0 文件链接/语法失败 | 修复对应路径/语法；不靠移除文件规避 |
| fixture 测试失败 | 保留失败日志和命令，核查输入保护或工具行为变化 |
| 缺外部依赖或 GPU | lane 记 pending，说明解除条件；不记 passed |
| 能力明确不支持某组合 | 记 not-applicable，关联设计/支持范围 |
| 历史已知失败 | 固定版本和签名、记录风险；不自动增加宽松阈值 |

工具测试仅在临时目录创建小型 Git 仓库。运行服务或探针时按 [共享资源约定](contributing.md#5-共享节点与产物管理) 限定本任务资源，不能为自动门禁无条件抢占设备。

## 5. 证据留存

短期日志放 `artifacts/<task>/`；交付文档记录实际命令、解释器/镜像、SHA、断言和汇总。长期证据需要稳定存放位置，因为 ignored 日志不会随 Git 提交。当前及历史结果见 [交付记录](delivery-validation.md)，记录格式见 [validation-record](../templates/validation-record.md)。

## 版本升级与发版门槛

按 [契约与影响](../skills/upgrading-sglang-hcu-upstream-first/references/contracts-and-impact.md) 记录选测与失效条件；选测/CI 本身变化用独立清单核对，必测 skip/xfail 不作通过。实际 wheel/image/embedded 验收及候选/last-good 分离见 [升级发版 Skill](../skills/upgrading-sglang-hcu-upstream-first/SKILL.md)。新增这些方法不代表本仓已经接入硬件 runner 或发布流水线。

## 网页快照维护

[离线导览](../architecture.html) 内嵌当前文档与 Skill 内容，不在浏览时读取外部网络。快照不再要求在 PR 内重建：PR 合入基分支后由维护者统一运行 `python3 tools/build_guide.py` 重建并提交；`--check` 只读比较，用于事后核对快照与共享内容是否同步，过期时非零退出。`.gitattributes` 将 `architecture.html` 标记为 `-merge`，合并冲突时保留当前分支版本，避免生成物被逐块错误合并。完整原文仍在 docs/skills/tools 等目录维护，不直接手改生成页。

浏览器或 DOM 验证覆盖页面内跳转、文档章节链接、搜索与无结果状态、请求复制反馈、移动导航和历史返回；实际视觉渲染与 DOM 测试分别记录，不以语法或链接检查代替渲染结论。快照检查不在 L0 runner 配方内：过期快照由维护者在合入基分支后重建，并用 `--check` 事后核对；接入平台后才形成自动 CI。

模块迁移规划页另由 `python3 tools/build_migration_plan.py --check` 检查计划定义、保存的源码盘点与 HTML 是否一致；该命令不重新访问输入仓库。三份来源版本变化后按 [规划维护指南](sglang-das-migration-plan.md#4-重新采集与维护) 显式重新采集，不能把缓存页面通过当作当前源码已审计。

当前 `hcu_sglang` 的入口、轻量导入、命名空间和显式 launcher 有仓库测试；真实依赖下的严格加载、wheel 与服务分别记录在 [开发迁移记录](hcu-sglang-development.md)。不得将仓库测试总数理解为全部 GPU/模型已验。
