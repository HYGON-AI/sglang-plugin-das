# 生产兼容能力说明（F14 / F15 / F16）

> **本文用途**：说明本仓 `sgl-router` 新增的生产兼容启动参数、Header 转发、业务 Request ID 与入站 API Key 规则、HTTP PD 配置示例、兼容性/回退方式及验证边界。上游功能与工程布局见 [README.md](README.md)、[REFERENCE.md](REFERENCE.md) 与 [UPSTREAM.md](UPSTREAM.md)。

## 1. 能力与来源

| 编号 | 能力 | 上游参考 | 本仓实现 |
|---|---|---|---|
| F14 | 可配置 Header 转发白名单 | PR [#29206](https://github.com/sgl-project/sglang/pull/29206)（closed，未合并，仅作设计参考）；生产 SMG fork `routers/header_utils.rs`（`parse_forward_header_allowlist` / `should_forward_request_header_with` / `PROTECTED_FORWARD_HEADERS`） | `src/server/header_utils.rs`、`src/proxy/mod.rs`、`src/proxy/grpc.rs`、配置与 CLI |
| F15 | 业务 Request ID 提取、镜像、校验 | PR [#8415](https://github.com/sgl-project/sglang/pull/8415)；生产 SMG fork `routers/header_utils.rs`（`extract_business_req_id` / `is_valid_business_req_id` / `BUSINESS_REQ_ID_HEADER` / `COMPAT_REQ_ID_HEADER` / `MAX_BUSINESS_REQ_ID_LEN`）与 `middleware.rs` | `src/server/header_utils.rs`、`src/server/app.rs`、`src/server/grpc.rs`、配置与 CLI |
| F16 | 入站 API Key 鉴权 | PR [#10826](https://github.com/sgl-project/sglang/pull/10826)；生产 SMG fork `middleware.rs`（`AuthConfig` / `auth_middleware`，恒定时间比较） | `src/server/auth.rs`、`src/server/error.rs`、`src/proxy/*`、配置与 CLI |

以上能力均只修改 Router，不修改 SGLang 引擎，不包含自研 KV Events array 兼容补丁 `751ace139a`。代码按新版 Router 中间件、配置与代理结构重新实现，未直接 cherry-pick 旧布局 PR。

## 2. 启动参数与默认行为

| 参数 | 默认 | 行为 |
|---|---|---|
| `--api-key <KEY>` | 未设置 | 入站客户端鉴权。设置后，推理/管理业务路由要求 `Authorization: Bearer <KEY>`；缺失、格式错误或错误返回 HTTP 401 + `WWW-Authenticate: Bearer`，错误码 `unauthorized`。使用 `subtle` 恒定时间比较；日志、错误响应、Trace、Metrics 不包含密钥。空值或非法 HTTP Header 字符在启动时报错。 |
| `--worker-api-key <KEY>` | 未设置 | Router 访问 Worker 的出站鉴权（原有参数，语义扩展）。设置后，推理请求、`/abort_request`、Worker 信息与管理转发都使用该 Bearer；优先级高于客户端传入的 `Authorization`。 |
| `--worker-management-api-key <KEY>` | 未设置 | `/workers` 变更接口的原有管理鉴权，保持独立；入站 `--api-key` 不能代替它。 |
| `--forward-request-headers <NAME...>` | 空 | 在内置白名单之上追加转发到 Worker 的 Header；可空格分隔或重复。名称不区分大小写；受保护协议/控制 Header 或非法名称在启动时报错（`--forward-request-headers: ...`）。未配置时保持上游默认行为。 |
| `--request-id-headers <NAME...>` | `x-req-id x-request-id` | 未提供 `x-req-id` 时按顺序查找的 Request ID Header；名称不区分大小写并去重；非法名称启动时报错。 |

三类凭据严格分离：

| 参数 | 用途 | 作用位置 |
|---|---|---|
| `--api-key` | 客户端访问 Router 的入站鉴权 | Router 入站 HTTP/gRPC 推理与管理业务路由 |
| `--worker-api-key` | Router 访问 Worker 的出站鉴权 | Worker 推理请求、`/abort_request`、`/flush_cache`、`/server_info`、`/model_info` 及 Worker 探测 |
| `--worker-management-api-key` | Worker 管理接口鉴权 | `/workers` POST/PUT/DELETE |

## 3. Header 转发规则

- **内置白名单（默认始终生效）**：`authorization`、`x-request-id`、`x-correlation-id`、`traceparent`、`tracestate`、`x-data-parallel-rank`、`x-request-id-*`、`x-sgl-*`、`x-sglext-*`。
- **可配置白名单**：`--forward-request-headers` 只做“加项”，不会移除内置规则；匹配不区分大小写。需要 P/D 同时收到原始 `x-req-id` 时，将其加入该参数；不配置时 `x-req-id` 仍会通过 F15 镜像为 `x-request-id`（内置转发）到达 Worker。
- **受保护 Header（配置中拒绝）**：`host`、`connection`、`keep-alive`、`proxy-authenticate`、`proxy-authorization`、`te`、`trailer`、`trailers`、`transfer-encoding`、`upgrade`、`content-length`、`content-encoding`、`content-type`、`x-sgl-decode-url`、`x-data-parallel-rank`、`x-sgl-messages-stream`。
- **HTTP 与 gRPC**：`Proxy::forwarded_headers` 与 `forward_grpc` 共用同一 `should_forward_request_header_with` 判定；HTTP PD 的 Prefill 与 Decode 均使用同一转发规则。
- **凭据交互**：配置 `--api-key` 时，客户端入站 `Authorization` 不会转发给 Worker；配置 `--worker-api-key` 时，该凭据始终覆盖/替换任何入站 `Authorization`；两者均未配置时保留上游原样透传 `authorization` 的行为。
- **OTel Trace**：`inject_trace_context` 在 Header 筛选之后执行，`traceparent`/`tracestate` 的续接与注入不受白名单影响；入站合法 `traceparent` 继续沿用其 trace id，并在 Router span 下重新注入下游 span id。

## 4. Request ID 提取、镜像与校验规则

- 来源：优先 `x-req-id`；不存在时按 `--request-id-headers` 顺序（默认 `x-req-id`、`x-request-id`）取首个存在的 Header。
- 镜像：合法 `x-req-id` 覆盖写入 `x-request-id`（与生产 SMG 一致）；两者同时存在且不同时，以 `x-req-id` 为准，`x-request-id` 被镜像覆盖（不报错）。
- 校验（`x-req-id` 与作为业务 ID 的配置 Header 共用）：非空、长度 ≤ 256 字节、仅允许可见 ASCII `0x21-0x7e`；同名 Header 重复且值不同 → 400；重复且值相同 → 接受。
- 失败响应：HTTP 400，JSON 错误码 `invalid_business_request_id`（Header `x-router-error-code: invalid_business_request_id`），错误消息为 `x-req-id ...` 或对应 Header 名的原因；请求不会进入 Worker。
- 未提供业务 ID：保持新版 Router 原有行为（日志 `request_id="-"`，不额外生成业务 ID）。
- 日志：镜像后的业务 ID 作为访问日志 `request_id` 字段输出，可直接检索。
- 不同 ID 语义保持独立：业务 Request ID（`x-req-id` / 镜像后的 `x-request-id`）、Router 访问日志 request_id、OpenAI 响应 ID（如 `chatcmpl-*`）、SGLang 引擎内部 RID、OpenTelemetry Trace ID 不强制相等，也不互相替代。

## 5. HTTP PD 配置示例

```bash
sgl-router \
  --model-id zai-org/GLM-5.3-Flash \
  --worker-urls http://prefill-1:30000 http://prefill-2:30000 http://decode-1:30000 \
  --policy round_robin \
  --api-key "$ROUTER_API_KEY" \
  --worker-api-key "$ENGINE_API_KEY" \
  --worker-management-api-key "$MANAGEMENT_API_KEY" \
  --forward-request-headers x-req-id x-router-id x-session-id \
  --request-id-headers x-req-id x-request-id x-correlation-id \
  --enable-trace \
  --otlp-traces-endpoint http://otel-collector:4317
```

说明：静态 `--worker-urls` 下 Worker 的 Prefill/Decode 角色由 `/server_info` 发现；Kubernetes 部署可使用 `--service-discovery` 及 `--prefill-selector`/`--decode-selector`（详见 [REFERENCE.md](REFERENCE.md)）。`--worker-api-key` 与 `--api-key` 应使用不同凭据，避免客户端凭据与 Worker 出站凭据混用。

## 6. 兼容性与回退

- **未配置新参数**：`--api-key` 不启用入站鉴权；`--forward-request-headers` 为空时只使用内置白名单；`--worker-api-key` 未设置且无入站 `--api-key` 时保留 `Authorization` 透传；`--request-id-headers` 使用默认 `x-req-id, x-request-id`。F15 对 `x-req-id` 的镜像与校验默认生效，这是新增业务兼容行为；不携带 `x-req-id` 的旧客户端行为不变（`x-request-id` 仍按原语义读取与转发，但会接受长度/字符校验）。
- **回退**：所有改动均为 Router 侧增量，未改 SGLang 引擎、现有 `hcu_sglang` 插件与打包流程；可按提交 revert（F16 `feat(sgl-router): add inbound API key authentication`、F14 `feat(sgl-router): support configurable header forwarding`、F15 `feat(sgl-router): preserve and validate business request IDs`）或运行时移除对应启动参数。移除 `--api-key` 即关闭入站鉴权；移除 `--forward-request-headers` 即回到内置白名单；移除 `--request-id-headers` 回到默认列表。

## 7. 验证记录与未验证项

本轮本地验证环境：WSL Ubuntu 24.04，Rust 1.92.0，`--locked`，依赖经 rsproxy 获取；仓库原有 Python 门禁在本机 Windows 环境执行并与干净 `main` 基线对照。

已执行（2026-12-18，最终结果）：

- `cargo fmt --check` 通过；`cargo metadata --locked --format-version 1` 通过；`cargo build --locked --bin sgl-router`（dev，2m38s）通过；`cargo build --locked --release --bin sgl-router`（release，4m32s）通过；
- `cargo test --locked --lib`：1297 passed；`cargo test --locked --test component -- --skip chat_render_parity_matrix`：146 passed（1 filtered：`chat_render_parity_matrix` 需本机 HF 模型快照）；`cargo test --locked --test proxy`：271 passed / 1 ignored；
- `cargo test --locked --test tracing --test tracing_pd --test tracing_http --test tracing_sampling --test tracing_decode_admit`：各 1 passed；
- F14/F15/F16 专项：`server::header_utils`（8 passed）、`server::auth`（4 passed）、`config::cli`（含新增参数/校验）、`server::app`（业务 ID 日志/密钥不泄露）；`tests/proxy` 的 `auth`（5 passed）、`request_id`（7 passed）、`header_forwarding`（3 passed）；
- HTTP PD Mock 联合验证：`tests/production_compat_pd.rs`：1 passed（1 Router + 2 Mock Prefill + 1 Mock Decode + OTLP Collector），覆盖鉴权、Request ID、Header 转发、P/D 一致、Worker 凭据隔离、Streaming/Non-streaming、OTel Trace 关联与拒绝请求不进入 Worker；
- `python ci/l0_gate.py`：passed（1143 Python files，8 skills，0 errors）；`python tools/build_guide.py --check`：up to date；`python -m unittest discover -s tests -v`：401 tests，8 failures / 61 errors / 57 skipped，与同机干净 `main` 基线失败集合一致（既有环境问题，无新增失败）。

未验证：真实 SGLang 引擎与真实模型、真实 1P1D 部署、Kubernetes E2E、真实多模态/Tools/Thinking/input_ids 端到端、DCU/HCU 硬件相关验证；上游完整 `tests/e2e` 套件。GitHub Actions 中新增检查若仍处于 `action_required`，需维护者批准后才会实际执行。

## 8. 参考与复用来源

- 上游 PR：#29206（closed，未合并）、#8415、#10826；
- 生产 SMG fork（调查副本 `smg-tokenizer-investigation/src/smg-fork-0.3.2-trace-headers`）：
  - `src/routers/header_utils.rs`：`parse_forward_header_allowlist`、`should_forward_request_header_with`、`forward_header_allowlist_from_config`、`PROTECTED_FORWARD_HEADERS`、`extract_business_req_id`、`is_valid_business_req_id`、`BUSINESS_REQ_ID_HEADER`、`COMPAT_REQ_ID_HEADER`、`MAX_BUSINESS_REQ_ID_LEN`；
  - `src/middleware.rs`：`AuthConfig`、`auth_middleware`、`RequestIdLayer`、`generate_request_id`；
  - `src/config/validation.rs`：`validate_forward_headers`；
  - `src/routers/http/pd_router.rs`：`extra_forward_headers` 在 P/D 双发请求上的应用。
- 本仓在新版 Router 的 `AppContext`/`Proxy`/axum 中间件结构上重新实现并补充了单元、集成及 HTTP PD Mock 测试；未修改 SGLang 引擎。
