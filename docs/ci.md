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
| L0 运行时处置快照 | 从 triage 文件范围与当前 decisions 重算 closure，缺失或过期时失败；含全量 decisions 摘要，范围外决定变化也需重建 | 实现正确性、GPU/模型等价；implemented 不自动晋升 validated |
| L0 迁移文件头 | 按两份来源合同检查来源路径、SHA256、声明状态及原始头部；迁移/抽取副本逐行保留来源声明，来源无声明者只登记、不补造 | 原创接线、未登记迁移文件、来源仓本身的许可完整性、法律审查 |
| L0 Skill | 名称/描述、名称与目录一致、agents prompt 与资源文件链接 | 完整 YAML 语义或 Agent 行为质量 |
| L0 文档 | Markdown 相对文件链接存在性 | 锚点有效性、HTML 链接、Mermaid 渲染或可读性 |
| L0 阶段边界 | 校验 hcu_sglang/pyproject 布局、禁止旧根包与全局启动文件、检查旧 namespace import | 所有可能包名的通用业务代码检测 |
| unittest | 隔离 Git fixture、loader 与确定性响应验收工具契约 | 外部 plugin 的模型与 GPU 可用性 |

新增文档除执行 L0 外，还要人工/工具核对标题锚点、图文、HTML 导览和当前/规划标注。修改 Skill 后使用维护环境的 Skill validator 核对 frontmatter 与元信息；这些额外工具不成为本库的运行依赖。

## 2. 自动化接入现状

GitHub Actions 已配置以下 workflow（配置文件存在不等于真实触发已验证）：

| 文件 | 触发 | 内容 | 依赖 |
|---|---|---|---|
| [.github/workflows/quality-gate.yml](../.github/workflows/quality-gate.yml) | PR | 复用 `HYGON-AI/quality-gate` 的 PR 门禁 | 组织复用 workflow |
| [.github/workflows/pr-unit-tests.yml](../.github/workflows/pr-unit-tests.yml) | 仅在 PR 添加 `ci-hcu` 标签时（`labeled`） | 打标签后同时运行两套测试：在 `ubuntu-latest` 通过 [tests/hosted_unit_tests.py](../tests/hosted_unit_tests.py) 运行离线 unittest 子集，在自托管 `hygon-build` 容器内运行全量 `unittest discover`。两者均经 `unittest-xml-reporting` 输出 `reports/junit.xml`，由 `report-hosted` / `report-full` 两个只读 artifact 的发布 job 用 `EnricoMi/publish-unit-test-result-action@v2` 发布 `单元测试结果` / `全量单元测试结果` check、各自评论与失败行内注解 | GitHub 官方 runner（Docker action）、`unittest-xml-reporting==4.0.0`、`PyYAML`；全量 job 另需自托管 `hygon-build`、`vars.PIP_INDEX_URL`、`vars.PIP_TRUSTED_HOST`、`pytest`、`meteorjson`；`checks: write` / `pull-requests: write` 仅属于两个发布 job |
| [.github/workflows/nightly-wheel.yml](../.github/workflows/nightly-wheel.yml) | push `main` / `release/**` / 手动 dispatch（无 `ref` 输入） | [packaging/build.sh](../packaging/build.sh) 构建 wheel；push 时经 CIUpload 上传 `das_nightly/dtk2610`，dispatch 只保留 artifact | 自托管 runner `hygon-build`、`vars.HARBOR_SITE`、`vars.PYPI_URL`、`secrets.PYPI_PASSWORD` |

PR 单元测试使用 `pull_request_target` 的 `labeled` 事件，仅在维护者添加 `ci-hcu` 标签后运行，不随 `opened` / `synchronize` 等 PR 更新自动触发；标签由 [pr-hcu-test.yml](../.github/workflows/pr-hcu-test.yml) 的清理 job 在 HCU 门禁结束后移除，重新测试需再次添加标签。workflow 在基线仓库上下文中检出 `refs/pull/<编号>/head`，因此 fork PR 也能由发布 job 写回 check 和评论。两个发布 job 持有写权限但不检出 PR 代码，只读各自的 `junit-xml-hosted` / `junit-xml-full` artifact；执行 PR 代码的 `unit-tests` / `full-unit-tests` job 只有 `contents: read`，checkout 设置 `persist-credentials: false`。测试失败时仍用 `if: always()` 上传 XML，缺少报告则 `if-no-files-found: error` 直接失败。`unittest-xml-reporting` 为每个 `<testcase>` 写出 `file` 与 `line`，供 Files changed 的行内注解定位；`comment_title` 用于更新原评论，两个套件使用独立的 `check_name` 避免互相覆盖。

官方 `ubuntu-latest` 没有本仓运行时所需的 torch / SGLang / HCU 栈，因此标签触发的托管子集通过 [tests/hosted_unit_tests.py](../tests/hosted_unit_tests.py) 的 `load_tests` 只加载 `HOSTED_TEST_MODULES` 中确认可在纯 Python 托管环境通过的 70 个离线测试模块；用例仍留在各自原有的 `tests/test_*.py`，不复制或搬迁。该聚合入口刻意不命名为 `test_*.py`，避免全量 unittest discovery 重复加载。新增离线测试时把模块名加入 `HOSTED_TEST_MODULES`。该套件产出 `junit-xml-hosted`，由 `report-hosted` 发布 `单元测试结果` check 与 `PR 测试结果（托管子集）` 评论。

同一 `ci-hcu` 标签还会并行触发全量运行时套件。`resolve-image` job 检出**基线分支**的 `pyproject.toml`，读取 `[project].version` 并拼出 `10.16.1.152:5000/hcu/base_env/sglang:<包版本>-latest`（当前 main 的 `1.0.0.dev0` 对应 `1.0.0.dev0-latest`），PR 修改自身版本号不能切换基础设施镜像。`full-unit-tests` job 在 `hygon-build` 的该镜像容器内补装 `unittest-xml-reporting` / `pytest` / `PyYAML` / `meteorjson`，运行 `python3 -m xmlrunner discover -s tests -v --output-file reports/junit.xml`，不开启 `HCU_PLUGIN_RUN_GPU_TESTS` 等硬件 opt-in 开关；产出 `junit-xml-full`，由 `report-full` 发布 `全量单元测试结果` check 与 `PR 测试结果（全量）` 评论。`full-unit-tests` 仍只有 `contents: read` 且 checkout 设置 `persist-credentials: false`。

nightly 在构建期把版本打成 `<pyproject 版本>+hcu.<YYMMDDHHMM>.g<commit6>.sglang<版本>`，产物即最终包，不做上传后改写。发版线的 `pyproject.toml` 包 `version` 与目标 sglang 版本对齐（如 `1.0.0`、`0.5.23`、`0.5.22`），main 使用目标 sglang 版本的 `.dev*` 开发号；同一个 nightly 目录里可直接按公共版本分辨 wheel 属于哪条线。戳末尾的 sglang 版本取自 `pyproject.toml` 的依赖钉，用于追加追溯；仓库里有线卡 `ci/line_card.json` 时依赖钉、线卡和包版本必须一致（[治理](governance.md#7-分支与发版线2026-12-08-定)）。push `main` / `release/**` 时构建并上传 `das_nightly/dtk2610`；main 上传 `.dev*` 开发版本，release 线上传对齐版本（push 事件执行被推分支上的 workflow 文件，release 分支需先同步本文件）。手动 dispatch 没有 `ref` 输入，只按默认 checkout 构建发起运行所在分支的 HEAD，不能指定分支、tag 或 commit，版本戳里的 `g<commit6>` 与实际产物同源。[.workflow/l0-gate.yml](../.workflow/l0-gate.yml) 仍只是 runner-neutral 命令配方，nightly 不执行 L0 与单测；workflow 生效前需完成一次真实 push 触发核对并记录结果。

## 3. 验证分层与运行时门禁规划

| 层 | 内容 | 环境依赖 | 责任归属（红了怪谁） | 当前状态 |
|---|---|---|---|---|
| L0 | 纯 CPU 结构/合约单测：AST、Skill/资源、链接、阶段边界、工具契约 | 无 GPU、无 sglang | 本仓结构 | 已实现（`ci/l0_gate.py` + unittest discover） |
| L1 | vendor 算子库准入单测：直调 lightop/aiter 等内部算子库**原生 API** 的数值与支持面准入 | GPU（或 mock），无 sglang 树 | 算子库/准入清单 | 规划；散见 adapter 仓 tests/kernels 的对拍资产待按边界收编 |
| L1.5 | 对应 sglang 版本的 layer 层单测：tiny Engine model smoke（5 家族 × eager/graph）+ 官方 `test/registered` 选测；adapter 格与 adapter+plugin 格复用同一清单，nodeid 级 diff | GPU + sglang 树（+adapter） | sglang 集成；叠加差异归 plugin | 工具已备（adapter 仓 `tools/l15_model_smoke`，三树 adapter 格全绿）；adapter+plugin 格接入中 |
| L1.6 | plugin 补充的 layer 层单测：特有模型 tiny 家族（bailing/dspark/hunyuan/glm4_moe/minimax_m2/qwen3_5）、layer hook 直调断言 | GPU + sglang 树 + adapter + plugin | plugin | 规划；雏形为 `tests/runtime/` 单点，待正名收编（vendor 原生 API 直调的归 L1） |
| coverage 门 | 基准模型在引擎上的规则评估：CoverageModel 用一个小模型逐层覆盖主流结构，答案是程序生成的算术题；指标为通过率、乱码率、与参考输出的一致率 | GPU + sglang 树 + adapter + plugin + CoverageModel checkpoint | plugin（引擎接入） | 规划；引擎接入未做。接入后作为拉线和 release 线合入门的一层，L1 改为线上的夜间回归（[治理](governance.md#7-分支与发版线2026-12-08-定)） |
| L2 | 端到端模型单测：真实权重、请求/服务、gsm8k 数值、serving 冒烟 | GPU + 权重 + 组合部署 | 部署组合整体 | 按需执行（gsm8k 工具已有） |

边界口径与放行顺序：

- **L1/L1.5 按「被测对象归属」划**：测 vendor 库原生 API → L1；测 sglang 封装后的算子路径（会被 adapter seam 替换）→ L1.5。
- **L1.6 与 L1.5 平行**（同层深度的 plugin 专属补充），不是更深；编号不表示深度递进。
- **coverage 门复用真实实现**：每个特征的层走对应模型在引擎里的同一个类，不为基准模型另写一套，否则测不到真实路径。
- **放行顺序**：adapter 格 L1.5 绿 → adapter+plugin 格 L1.5 diff 干净 → L1.6 绿 → coverage 门（接入后）→ L2；每级失败定位到唯一责任仓，不得假定任何两个最新 HEAD 兼容。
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

### CPU 测试的启动环境与代码指纹

冷导入与命令行枚举测试用 `python -S` 启动子进程，且 `PYTHONPATH` 仅指向当前仓库，排除容器全局 `sitecustomize`、已安装 Adapter 入口和外部路径预加载 `torch` 的影响。这只隔离测试进程，不改变实际服务的启动方式。命令行测试的最小依赖替身应包含调用方实际使用的 `is_record`、`field_names` 接口。L2Norm 的 vendor 分支测试在导入被测模块前提供替身 `sgl_kernel.l2norm`，让模块自行选择该分支；该测试验证接线与形状恢复，不验证 GPU 算子数值。

迁移代码指纹统一使用 `tools/build_migration_manifest.py` 的 `node_hash`。Python 3.12 为函数和类增加的空 `type_params=[]` 不表示代码逻辑变化，计算指纹时只移除这个空字段；实际类型参数、函数内容和常量仍参与计算，原语法树保持不变。生成与检查使用同一规则，历史 manifest 的源版本和预期指纹不批量刷新。若统一格式后仍不匹配，应审查实际代码差异，不把历史迁入快照改写为当前实现完全相同的证明。

工具测试仅在临时目录创建小型 Git 仓库。运行服务或探针时按 [共享资源约定](contributing.md#5-共享节点与产物管理) 限定本任务资源，不能为自动门禁无条件抢占设备。

## 5. 证据留存

短期日志放 `artifacts/<task>/`；交付文档记录实际命令、解释器/镜像、SHA、断言和汇总。长期证据需要稳定存放位置，因为 ignored 日志不会随 Git 提交。当前及历史结果见 [交付记录](delivery-validation.md)，记录格式见 [validation-record](../templates/validation-record.md)。

## 版本升级与发版门槛

按 [契约与影响](../skills/upgrading-sglang-hcu-upstream-first/references/contracts-and-impact.md) 记录选测与失效条件；选测/CI 本身变化用独立清单核对，必测 skip/xfail 不作通过。实际 wheel/image/embedded 验收及候选/last-good 分离见 [升级发版 Skill](../skills/upgrading-sglang-hcu-upstream-first/SKILL.md)。上游出新 tag 后的回归、对账与拉线步骤见 [发版线](../skills/upgrading-sglang-hcu-upstream-first/references/release-lines.md)。新增这些方法不代表本仓已经接入硬件 runner 或发布流水线。

## 网页快照维护

[离线导览](../architecture.html) 内嵌当前文档与 Skill 内容，不在浏览时读取外部网络。修改共享文件或 [网页模板](../templates/architecture.html) 后，运行 `python3 tools/build_guide.py` 重新生成，随后运行 `python3 tools/build_guide.py --check`；后者只读比较，快照过期时非零退出。完整原文仍在 docs/skills/tools 等目录维护，不直接手改生成页。

浏览器或 DOM 验证覆盖页面内跳转、文档章节链接、搜索与无结果状态、请求复制反馈、移动导航和历史返回；实际视觉渲染与 DOM 测试分别记录，不以语法或链接检查代替渲染结论。当前 runner 配方包含快照检查，接入平台后才形成自动 CI。

模块迁移规划页另由 `python3 tools/build_migration_plan.py --check` 检查计划定义、保存的源码盘点与 HTML 是否一致；该命令不重新访问输入仓库。三份来源版本变化后按 [规划维护指南](sglang-das-migration-plan.md#4-重新采集与维护) 显式重新采集，不能把缓存页面通过当作当前源码已审计。

当前 `hcu_sglang` 的入口、轻量导入、命名空间和显式 launcher 有仓库测试；真实依赖下的严格加载、wheel 与服务分别记录在 [开发迁移记录](hcu-sglang-development.md)。不得将仓库测试总数理解为全部 GPU/模型已验。
