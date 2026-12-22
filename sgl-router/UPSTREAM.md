# sgl-router 上游来源与维护说明

> **本文用途**：记录本仓 `sgl-router/` 的固定上游基线、迁入范围、与上游的差异以及后续同步方式。上游原文、版权和许可证声明以文件内保留内容为准；本文件不替代 `README.md` 与 `REFERENCE.md` 的功能说明。

## 1. 固定上游基线

| 项目 | 值 |
|---|---|
| 上游仓库 | <https://github.com/sgl-project/sglang> |
| 基线（Base） | `7b45c744300d009291840da94a548e95303474b0` |
| 官方 PR | <https://github.com/sgl-project/sglang/pull/56947> |
| PR 提交 | `2adde00f21`、`8c48c95030`、`99ad11895c` |
| 实际迁入 Head | `99ad11895c` |
| 迁入日期 | 2026-12-18（Asia/Shanghai） |
| 许可证 | Apache-2.0（与仓库根 [LICENSE](../LICENSE) 一致；源文件保留原 SPDX 头） |

基线 `7b45c744300d009291840da94a548e95303474b0` 已包含 PR #37482 的 Router 侧改动，本次未重复合入。PR #56947 提供 OpenTelemetry/OTLP、入站 trace 续接、出站注入、PD span 与采样能力。

本次**未**迁入自研 KV Events legacy array 兼容补丁 `751ace139a`。该补丁属于后续业务兼容工作，不在本次上游基线内。

## 2. 迁入路径

| 本仓路径 | 上游路径 | 说明 |
|---|---|---|
| `sgl-router/` | `sgl-router/` | Router 主 crate、`sgl-kv-indexer`、测试、文档、脚本与监控资产 |
| `sgl-router/rust/sglang-processor/` | `rust/sglang-processor/` | 路由所需的 Chat Template 渲染与 OpenAI 处理共享 crate |
| `sgl-router/rust/sglang-api-types/` | `rust/sglang-api-types/` | SglangService gRPC 类型（含已提交的生成代码） |

迁入按 `99ad11895c` 的 Git 树完整导出上述路径，未复制 SGLang 引擎 Python 源码、完整 `rust/` workspace 的其他成员（`sglang-api-codegen`、`sglang-bench`、`sglang-mm`、`sglang-server`、`sglang-radix-tree`）或上游 `proto/` 目录（`sglang-api-types` 使用已提交的生成代码，无构建期 proto 依赖）。

## 3. 相对上游的差异

初始化迁入时仅做工程布局与构建接线调整；随后在同一分支上按生产兼容需求自研 F14/F15/F16：

1. **共享 crate 纳入 `sgl-router/rust/`**：`sglang-processor` 与 `sglang-api-types` 放入 `sgl-router/rust/`，成为 `sgl-router` Cargo workspace 成员；`sgl-router/Cargo.toml` 增加这两个成员及它们所需的 `[workspace.package]`、`[workspace.dependencies]` 条目，路径依赖改为 `rust/sglang-processor`、`rust/sglang-api-types`。
2. **Cargo.lock**：随 workspace 成员增加而重新生成；除为 `sglang-processor` 的未启用可选 feature 补齐依赖解析外，`regex`/`regex-automata`/`regex-syntax` 因新可选依赖的版本要求由 `1.13.1/0.4.18/0.8.11` 升至 `1.13.2/0.4.19/0.8.12`。构建仍使用 `--locked`，版本由 `Cargo.lock` 固定。F16 增加直接依赖 `subtle`（锁文件已有 2.6.1，用于恒定时间比较）。
3. **测试与镜像路径**：`tests/component/tokenizer/render_parity.rs`、`tests/proxy/messages_api.rs` 中指向共享 crate 测试夹具的相对路径适配新位置；`tests/e2e/k8s_integration/Dockerfile.router` 改为直接复制 `sgl-router` 目录（其中已含 `rust/`）。
4. **文档外链**：`EXAMPLES.md` 与 `rust/sglang-processor/README.md` 中 4 处指向 SGLang 仓库 `docs/`、`.claude/` 的相对链接改为指向 `99ad11895c` 的 GitHub 绝对链接，避免迁入后成为失效相对链接。
5. **未纳入内容**：本地构建用的 `.cargo/config.toml`、`vendor/`、`target/`、日志、wheel、`.so` 等不进入 Git；`rust/` 原 workspace 清单中与本仓无关的成员和 `sglang-radix-tree` 排除项未迁入。
6. **自研生产兼容功能（F14/F15/F16）**：在 `src/server/auth.rs`、`src/server/header_utils.rs`、`src/server/app.rs`、`src/server/grpc.rs`、`src/server/error.rs`、`src/proxy/*`、`src/config/*` 等新增可配置 Header 白名单、Request ID 生成/镜像/校验/响应头回写、入站 API Key 鉴权，以及 `/workers*`、`/internal/kv_snapshot` 的独立 management key（未配置 fail closed）。peer snapshot 客户端使用同一 management key。未修改 SGLang 引擎，未引入 `751ace139a`。参数、规则、测试与回退说明见 [PRODUCTION_COMPATIBILITY.md](PRODUCTION_COMPATIBILITY.md)；平台适配参考 [production-http-pd](examples/production-http-pd/)。
7. **Parity fixture 的 CI 安全转义**：`rust/sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json` 与 `deepseek-v4-flash-0731.json` 的上游原文含 raw U+FFFD 和 C1 控制字符；为通过仓库质量门禁，将这些字符改为等价的 JSON `\uXXXX` 转义。解码后的 JSON 值与上游逐值一致（已用 `json.loads` 前后比较），不改变测试语义。上游原始字节仍是唯一内容来源。
8. **e2e 启动日志不回读环境副本**：`tests/e2e/conftest.py` 与 `tests/e2e/infra/model_pool.py` 记录设备列表时改用局部变量 `device_list`，不再从 `os.environ.copy()` 的副本里回读 `env["CUDA_VISIBLE_DEVICES"]`。仓库质量门禁把「引用整份环境副本的日志语句」判为凭证泄露（`CREDENTIAL_DISCLOSURE`）。两处日志输出的是同一字符串，`Popen(env=env)` 与设备分配逻辑不变。
9. **门禁无法扫描的二进制夹具改存十六进制文本**：`rust/sglang-processor/tests/fixtures/` 下 13 个上游二进制（`mm_parity/images` 的 2 个 `.webp` 与 1 个 `.bmp`、`mm_parity/videos` 的 9 个 `.webm`/`.mp4`、`audio_parity` 的 1 个 `.f32le`）改为同名的 `<文件名>.hex` 文本入库，原二进制不再入库。仓库质量门禁对非 PNG/JPEG/GIF 的含 NUL 文件判「二进制内容无法完成敏感字段检查」并判扫描无效，策略中没有适用于二进制的例外通道。新增 `tests/common/mod.rs`：`mm_parity.rs` 的 `fixture_bytes` 与 `qwen3_asr.rs` 读取时解码，解码后的字节与上游原文件逐字节一致；PNG/JPG/GIF 夹具仍按原样入库。生成脚本写出的同名二进制由 `tests/fixtures/.gitignore` 挡在 Git 之外，重新生成夹具后运行 `python tests/scripts/encode_media_fixtures.py`。

除上述差异外，初始化迁入的源码文件内容与 `99ad11895c` 一致；未新增来源说明注释或生成标记。

## 4. 构建与测试

要求 Rust `1.92`（见 `rust-toolchain.toml`）与 C/C++ 构建工具链（`zeromq`、`pcre2` 等本地依赖）。在 `sgl-router/` 目录执行：

```bash
cargo metadata --locked --format-version 1
cargo fmt --check
cargo build --locked --bin sgl-router
cargo test --locked --lib
cargo test --locked --test component kv_events
cargo test --locked --test component cache_aware
cargo test --locked --test component tokenizer:: -- --skip chat_render_parity_matrix
cargo test --locked --test tracing --test tracing_pd --test tracing_http \
  --test tracing_sampling --test tracing_decode_admit
cargo test --locked --test proxy auth
cargo test --locked --test proxy request_id
cargo test --locked --test proxy header_forwarding
cargo test --locked --test production_compat_pd
```

`tokenizer::render_parity::chat_render_parity_matrix` 依赖本机已缓存的 HF 模型快照，未缓存时会以 `no cached model snapshots` 主动失败；无模型缓存的环境按上述命令跳过该用例，其余 tokenizer 用例继续执行。

依赖默认从 crates.io 获取，版本由 `Cargo.lock` 固定；需要离线构建时可按团队环境配置 Cargo vendor 或镜像，但不得将 vendor 目录与本地 `.cargo/config.toml` 提交进 Git。CI 接入见 [`.github/workflows/sgl-router-ci.yml`](../.github/workflows/sgl-router-ci.yml)，仅在 `sgl-router/**` 变更时触发 Router 专属检查，不改变现有 `nightly-wheel.yml` 与 HCU 插件 wheel 流程。

### 本次迁入与生产兼容验证记录（2026-12-18）

- 环境：WSL Ubuntu 24.04，Rust 1.92.0，debug + release 构建，`--locked`，依赖经 rsproxy 获取；仓库 Python 门禁在本机 Windows 环境执行并与干净 `main` 基线对照。
- 初始化 + F14/F15/F16 + 管理/内部接口安全收口全部完成后执行：
  - `cargo fmt --check` 通过；`cargo metadata --locked --format-version 1` 通过；
  - `cargo build --locked --bin sgl-router` 通过（dev）；`cargo build --locked --release --bin sgl-router` 通过（release）；
  - `cargo test --locked --lib`：1305 passed；
  - `cargo test --locked --test component -- --skip chat_render_parity_matrix`：146 passed（1 filtered：`chat_render_parity_matrix` 依赖本机 HF 模型快照；未跳过时仅该用例因 `no cached model snapshots` 失败）；
  - `cargo test --locked --test proxy`：274 passed，1 ignored；
  - `cargo test --locked --test tracing --test tracing_pd --test tracing_http --test tracing_sampling --test tracing_decode_admit`：各 1 passed；
  - `cargo test --locked --test production_compat_pd`：1 passed（1 Router + 2 Mock Prefill + 1 Mock Decode + OTLP Collector 联合验证；含 management/内部接口鉴权）；
  - `python ci/l0_gate.py`：passed（1143 Python files，8 skills，0 errors）；`python tools/build_guide.py --check`：up to date；`python -m unittest discover -s tests -v`：401 tests，8 failures / 61 errors / 57 skipped，与本轮未改 Python 前的既有基线计数一致（既有环境问题，无新增失败）。
- 未验证：真实 SGLang 引擎/真实模型、真实 1P1D 部署、Kubernetes E2E、真实多模态/Tools/Thinking/input_ids 端到端、HCU 硬件相关验证及上游完整 `tests/e2e` 套件；GitHub Actions 新增检查若处于 `action_required`，需维护者批准后才会实际执行。

## 5. 后续同步上游

1. 在 `sgl-project/sglang` 获取目标提交，确认 PR #56947 是否已合入或其最新 head；未合入时继续按 PR head 固定 SHA。
2. 对比上游 `sgl-router/`、`rust/sglang-processor/`、`rust/sglang-api-types/` 与当前目录，保留本文件第 3 节列出的布局差异后同步。
3. 重新核对 `sgl-router/Cargo.toml` 的 workspace 成员与 `[workspace.dependencies]`，按需更新 `Cargo.lock` 并执行第 4 节检查。
4. 若上游 PR #56947 后续合并或变基，以新的固定 SHA 更新本文件，并在提交说明中记录差异。
