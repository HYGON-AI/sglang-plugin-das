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
| `--api-key <KEY>` | 未设置 | 入站客户端鉴权。设置后，推理路由以及 `/flush_cache` 要求 `Authorization: Bearer <KEY>`；缺失、格式错误或错误返回 HTTP 401 + `WWW-Authenticate: Bearer`，错误码 `unauthorized`。使用 `subtle` 恒定时间比较；日志、错误响应、Trace、Metrics 不包含密钥。空值或非法 HTTP Header 字符在启动时报错。 |
| `--worker-api-key <KEY>` | 未设置 | Router 访问 Worker 的出站鉴权。设置后，推理请求、`/abort_request`、Worker 信息与管理转发都使用该 Bearer；优先级高于客户端传入的 `Authorization`。 |
| `--worker-management-api-key <KEY>` | 未设置 | Worker 管理/内部拓扑鉴权，保护 `/workers` 全部方法及子路由、`/internal/kv_snapshot`。未配置时这些接口 **fail closed**（HTTP 503 `worker_control_unavailable`），不会因“忘记配置”而公开。入站 `--api-key` 不能代替它。 |
| `--forward-request-headers <NAME...>` | 空 | 在内置白名单之上追加转发到 Worker 的 Header；可空格分隔或重复。名称不区分大小写；受保护协议/控制 Header 或非法名称在启动时报错（`--forward-request-headers: ...`）。未配置时保持上游默认行为。 |
| `--request-id-headers <NAME...>` | `x-req-id x-request-id` | 未提供 `x-req-id` 时按顺序查找的 fallback Request ID Header；名称不区分大小写并去重；非法名称启动时报错。fallback 值按生产 SMG 行为原样接受，不做业务 ID 字符/长度校验。 |

三类凭据严格分离：

| 参数 | 用途 | 作用位置 |
|---|---|---|
| `--api-key` | 客户端访问 Router 的入站鉴权 | 推理路由及 `/flush_cache`；不保护 `/workers` 或 `/internal/kv_snapshot` |
| `--worker-api-key` | Router 访问 Worker 的出站鉴权 | Worker 推理请求、`/abort_request`、`/flush_cache`、`/server_info`、`/model_info` 及 Worker 探测 |
| `--worker-management-api-key` | Worker 管理与内部拓扑鉴权 | `/workers` GET/POST/PUT/DELETE、`/workers/{id}`、`/internal/kv_snapshot` |

> `/internal/kv_snapshot` 由多 Router peer bootstrap 使用。配置管理 key 后，Router 的 peer snapshot 客户端会自动在同一次抓取中携带该 `Authorization`；未配置 key 时 peer bootstrap 不可用。

## 3. Header 转发规则

- **内置白名单（默认始终生效）**：`authorization`、`x-request-id`、`x-correlation-id`、`traceparent`、`tracestate`、`x-data-parallel-rank`、`x-request-id-*`、`x-sgl-*`、`x-sglext-*`。
- **可配置白名单**：`--forward-request-headers` 只做“加项”，不会移除内置规则；匹配不区分大小写。需要 P/D 同时收到原始 `x-req-id` 时，将其加入该参数；不配置时 `x-req-id` 仍会通过 F15 镜像为 `x-request-id`（内置转发）到达 Worker。
- **受保护 Header（配置中拒绝）**：`host`、`connection`、`keep-alive`、`proxy-authenticate`、`proxy-authorization`、`te`、`trailer`、`trailers`、`transfer-encoding`、`upgrade`、`content-length`、`content-encoding`、`content-type`、`x-sgl-decode-url`、`x-data-parallel-rank`、`x-sgl-messages-stream`。
- **Router 内部控制头**：`x-sgl-decode-url`、`x-sgl-messages-stream`、`x-data-parallel-rank` 由 Router 自己生成/剥离；客户端传入的同名头在推理入口被移除，不能借内置 `x-sgl-*` 前缀注入。配置 allowlist 也不能新增这些头。
- **HTTP 与 gRPC**：`Proxy::forwarded_headers` 与 `forward_grpc` 共用同一 `should_forward_request_header_with` 判定；HTTP PD 的 Prefill 与 Decode 均使用同一转发规则。
- **凭据交互**：配置 `--api-key` 时，客户端入站 `Authorization` 不会转发给 Worker；配置 `--worker-api-key` 时，该凭据始终覆盖/替换任何入站 `Authorization`；两者均未配置时保留上游原样透传 `authorization` 的行为。该“worker key 永远优先”是本仓的安全选择；生产 SMG 的 BYOK 是“用户 Authorization 优先、worker key 兜底”，两者不同，详见第 6 节。
- **OTel Trace**：`inject_trace_context` 在 Header 筛选之后执行，`traceparent`/`tracestate` 的续接与注入不受白名单影响；入站合法 `traceparent` 继续沿用其 trace id，并在 Router span 下重新注入下游 span id。

## 4. Request ID 提取、镜像与校验规则

- 来源：优先 `x-req-id`；不存在时按 `--request-id-headers` 顺序（默认 `x-req-id`、`x-request-id`）取首个存在的 fallback Header。
- 镜像：合法 `x-req-id` 覆盖写入 `x-request-id`（与生产 SMG 一致）；两者同时存在且不同时，以 `x-req-id` 为准，`x-request-id` 被镜像覆盖（不报错）。
- 校验：只对 `x-req-id` 执行业务 ID 校验：非空、长度 ≤ 256 字节、仅允许可见 ASCII `0x21-0x7e`；同名 `x-req-id` 重复且值不同 → 400；重复且值相同 → 接受。fallback Header（如 `x-request-id`、`x-correlation-id`）按生产 SMG 行为原样接受，不套用业务 ID 字符/长度校验。
- 生成：所有来源都缺失时，按生产 SMG 的形状生成 ID：chat 路径 `chatcmpl-`、completions `cmpl-`、generate `gnt-`、responses `resp-`、其他 `req-`，后接 24 位字母数字。生成值写入转发的 `x-request-id`（P/D 日志可关联），并在 HTTP 响应头 `x-request-id` 回写。
- 失败响应：非法 `x-req-id` 返回 HTTP 400，JSON 错误码 `invalid_business_request_id`（Header `x-router-error-code: invalid_business_request_id`），不生成替代 ID、不回写 `x-request-id`；请求不会进入 Worker。
- 401/其他错误：访问日志中间件先生成/回写 ID，再交给鉴权/处理器，因此 401 等错误响应也带 `x-request-id`；非法业务 ID 的 400 除外。
- 日志：业务 ID 或生成 ID 作为访问日志 `request_id` 字段输出，可直接检索。
- 不同 ID 语义保持独立：业务 Request ID（`x-req-id` / 镜像后的 `x-request-id`）、Router 访问日志 request_id、OpenAI 响应 ID（如 `chatcmpl-*`）、SGLang 引擎内部 RID、OpenTelemetry Trace ID 不强制相等，也不互相替代。

## 5. HTTP PD 配置示例

### 5.1 Kubernetes EndpointSlice（与生产 `ske-model` 形状一致）

生产 EndpointSlice 携带 `app`、`model`、`role`，不携带旧 SMG 的 `component`/`rank`，因此选择器必须按 EndpointSlice 标签写：

```bash
SGLANG_ROUTER_MAX_BODY_BYTES=536870912 sgl-router \
  --host 0.0.0.0 --port 8000 \
  --model-id glm53-flash \
  --tokenizer-path /data/models/GLM-5.3-Flash-CHANNEL-INT8-w8a8-v3-same-as-iter_0033200 \
  --service-discovery \
  --service-discovery-namespace ske-model \
  --prefill-selector app=glm53-flash-64k-group0-prefill,role=prefill \
  --decode-selector  app=glm53-flash-64k-group0-decode,role=decode \
  --policy cache_aware \
  --decode-policy power_of_two \
  --request-timeout-secs 72000 \
  --stream-idle-timeout-secs 72000 \
  --stale-request-timeout-secs 72000 \
  --api-key "$ROUTER_API_KEY" \
  --worker-management-api-key "$MANAGEMENT_API_KEY" \
  --forward-request-headers x-req-id x-request-id \
  --request-id-headers x-req-id x-request-id x-correlation-id x-trace-id \
  --log-format json \
  --enable-trace \
  --otlp-traces-endpoint http://otel-collector:4317
```

要点：

- P/D 角色和 bootstrap 端口由每个 Worker 的 `/server_info` 读取（`disaggregation_mode`、`disaggregation_bootstrap_port`）；不再需要 `--pd-disaggregation`、`--bootstrap-port-annotation` 或 `--service-discovery-port`。
- 端口取 EndpointSlice `ports[0]`。生产 P/D 的 `http` 端口都是 8080；部署前仍需核对目标切片端口顺序。
- RBAC 需要 `endpointslices` 的 `get/list/watch`；生产旧 Role 只有 `pods` 权限，不能原样复用。
- 探针使用 `/healthz`（liveness）与 `/readyz`（readiness）；`/health` 是永远 200 的 liveness 别名，不能用于 readiness。
- `--max-payload-size` 在本 Router 不存在；用 `SGLANG_ROUTER_MAX_BODY_BYTES`。
- `--prometheus-port` 不存在；`/metrics` 在 `--port` 主监听上。

### 5.2 静态 URL（P/D 角色仍由 `/server_info` 识别）

```bash
sgl-router \
  --model-id glm53-flash \
  --worker-urls http://prefill-1:8080 http://decode-1:8080 \
  --policy cache_aware --decode-policy power_of_two \
  --api-key "$ROUTER_API_KEY" \
  --worker-management-api-key "$MANAGEMENT_API_KEY"
```

静态 URL 不会把所有 Worker 当成 Plain：Router 启动后逐个读取 `/server_info` 的 `disaggregation_mode`/bootstrap 字段，识别 Prefill 与 Decode；若字段缺失则保持 Plain/拒绝 PD 路由。生产替换应优先使用 5.1 的 K8s 发现。

完整的非生产参考部署见 [`examples/production-http-pd/`](examples/production-http-pd/)。`--worker-api-key` 与 `--api-key` 应使用不同凭据，避免客户端凭据与 Worker 出站凭据混用。

## 6. 兼容性、安全边界与回退

- **未配置新参数**：`--api-key` 不启用入站鉴权；`--forward-request-headers` 为空时只使用内置白名单；`--worker-api-key` 未设置且无入站 `--api-key` 时保留 `Authorization` 透传；`--request-id-headers` 使用默认 `x-req-id, x-request-id`。F15 默认生成/回写 Request ID；不携带 `x-req-id` 的旧客户端行为会新增一个响应头 `x-request-id`，不改变请求体/响应体。
- **管理面 fail closed**：`--worker-management-api-key` 未配置时，`/workers*` 与 `/internal/kv_snapshot` 返回 503，不暴露 Worker 拓扑；生产部署必须配置。配置后，业务 `--api-key` 不能代替管理 key。
- **`/workers` 契约**：保留新版 Router 原生 `Vec<WorkerView>` Schema，不含旧 SMG 的 `{workers,total,stats}`。现有 `sglang-metrics-aggregator` 需要由 sidecar 归主适配字段与鉴权；Router 不复刻旧 Schema。
- **`/engine_metrics`**：当前 `ske-model` 的 VMServiceScrape/VMRule/ConfigMap 未发现消费者；当前 glm53 引擎 Pod 使用 `prometheus.io/path: /metrics`，旧 `glm52-*`/`glm5-base-prefill` 的 `/engine_metrics` 注解对应 0 副本。暂不实现；若后续确认外部消费者，再单独评估最小兼容。
- **BYOK 语义差异**：生产 SMG 的 `extract_auth_header` 是“用户 Authorization 优先、worker key 兜底”；本仓是“`--worker-api-key` 永远优先、配置 `--api-key` 时不转发客户端 Authorization”。后者防止客户端凭据覆盖 Router 出站凭据，是安全选择。若真实 BYOK 场景要求转发用户 key，应新增显式、受限的 BYOK 配置，不直接改变当前优先级。
- **401 格式**：本仓返回 JSON 错误信封 + `WWW-Authenticate: Bearer`；生产 SMG 为空体 401。当前没有证据表明客户端依赖空体；如现场客户端有兼容问题，再按实际失败补齐，不做无依据复刻。
- **回退**：所有改动均为 Router 侧增量，未改 SGLang 引擎、现有 `hcu_sglang` 插件与打包流程；可按提交 revert 或运行时移除对应启动参数。移除 `--api-key` 即关闭入站鉴权；移除 `--forward-request-headers` 即回到内置白名单；移除 `--worker-management-api-key` 会关闭管理与内部拓扑接口（fail closed），不会恢复公开访问。

## 7. 验证记录与未验证项

本轮本地验证环境：WSL Ubuntu 24.04，Rust 1.92.0，`--locked`，依赖经 rsproxy 获取；仓库原有 Python 门禁在本机 Windows 环境执行并与干净 `main` 基线对照。

已执行（2026-12-18，最终结果）：

- `cargo fmt --check` 通过；`cargo metadata --locked --format-version 1` 通过；`cargo build --locked --bin sgl-router`（dev）通过；`cargo build --locked --release --bin sgl-router`（release）通过；
- `cargo test --locked --lib`：1305 passed；`cargo test --locked --test component -- --skip chat_render_parity_matrix`：146 passed（1 filtered：`chat_render_parity_matrix` 需本机 HF 模型快照）；`cargo test --locked --test proxy`：274 passed / 1 ignored；
- `cargo test --locked --test tracing --test tracing_pd --test tracing_http --test tracing_sampling --test tracing_decode_admit`：各 1 passed；
- F14/F15/F16 专项：`server::header_utils`（10 passed）、`server::auth`（6 passed）、`server::app` Request ID（2 passed）、`server::routes::cache` snapshot（6 passed）；`tests/proxy` 的 `auth`（5 passed）、`request_id`（10 passed，含生成/回写/streaming/401/并发）、`header_forwarding`（3 passed，含客户端控制头剥离）；
- HTTP PD Mock 联合验证：`tests/production_compat_pd.rs`：1 passed（1 Router + 2 Mock Prefill + 1 Mock Decode + OTLP Collector），覆盖入站鉴权、worker 出站鉴权、management 鉴权、内部接口访问控制、Request ID、Header 转发、P/D 一致、Streaming/Non-streaming、OTel Trace 关联与拒绝请求不进入 Worker；
- 参考部署：`examples/production-http-pd/router.yaml` 离线 YAML 解析通过（5 个对象：ServiceAccount/Role/RoleBinding/Service/Deployment），未部署；
- `python ci/l0_gate.py`：passed（1143 Python files，8 skills，0 errors）；`python tools/build_guide.py --check`：up to date；`python -m unittest discover -s tests -v`：401 tests，8 failures / 61 errors / 57 skipped，与本轮未改 Python 前的既有基线计数一致（既有环境问题，无新增失败）。

未验证：真实 SGLang 引擎与真实模型、真实 1P1D 部署、Kubernetes E2E、真实多模态/Tools/Thinking/input_ids 端到端、真实 KV events、DCU/HCU 硬件相关验证；上游完整 `tests/e2e` 套件。GitHub Actions 中新增检查若仍处于 `action_required`，需维护者批准后才会实际执行。

## 8. 参考与复用来源

- 上游 PR：#29206（closed，未合并）、#8415、#10826；
- 生产 SMG fork（调查副本 `smg-tokenizer-investigation/src/smg-fork-0.3.2-trace-headers`）：
  - `src/routers/header_utils.rs`：`parse_forward_header_allowlist`、`should_forward_request_header_with`、`forward_header_allowlist_from_config`、`PROTECTED_FORWARD_HEADERS`、`extract_business_req_id`、`is_valid_business_req_id`、`BUSINESS_REQ_ID_HEADER`、`COMPAT_REQ_ID_HEADER`、`MAX_BUSINESS_REQ_ID_LEN`；
  - `src/middleware.rs`：`AuthConfig`、`auth_middleware`、`RequestIdLayer`、`generate_request_id`；
  - `src/config/validation.rs`：`validate_forward_headers`；
  - `src/routers/http/pd_router.rs`：`extra_forward_headers` 在 P/D 双发请求上的应用。
- 本仓在新版 Router 的 `AppContext`/`Proxy`/axum 中间件结构上重新实现并补充了单元、集成及 HTTP PD Mock 测试；未修改 SGLang 引擎。
