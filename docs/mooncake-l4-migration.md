# Mooncake L4 与 PD Router 迁移说明

> **main 移植说明（2026-12-31）**：本文随 `proj/sglang_L4_hicache` 的 HiCache / Mooncake 侧代码移植到 main（SGLang v1.0.1），正文保留原分支的说明。其中 PD Router 补丁与 PD drain / ACK 相关段落描述的是原分支的 PD 侧，未随本次移植进 main；文末“验证情况”是原分支当时的记录。本次移植的范围、对 v1.0.1 的适配与验证见[台账的移植处置一节](hcu-sglang-development.md#2026-12-31-l4-hicache-子系统移植台账摘录)。

## 适用范围

本轮在 plugin 的 `L4_hi_cache` 分支上迁入 SGLang DAS Spark !27、!39 和 !45 的相应功能。组合基线为官方 SGLang v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d`、adapter `1573258`、plugin 起点 `e77c086`。Mooncake 的 DFS 存储、Master RPC 和 Native wheel 保留在其各自交付链。DAS fork 与 adapter 本轮无源码变更。

对应的能力开发方法见 [hcu-plugin-dev](../skills/hcu-plugin-dev/SKILL.md)。逐项实现、兼容取舍和验证边界见 [开发迁移记录](hcu-sglang-development.md)。

`sglang_v0.5.22_dev4.1` 的适配差异与本地回归结果见 [dev4.1 合入记录](hcu-sglang-development.md#2026-12-05-mooncake-l4-合入-dev41)。

| 来源 | 本地提交 | 实施结果 |
| --- | --- | --- |
| !27 `00d6c63895` | `d839038` | 官方 request-private 槽位上的 load-back 一致回滚。请求仍持有外部加载的私有槽位时，PD 不提前发 cached prefix |
| !27 `00d6c63895` | `a712e5c` | DFS 读写探测、rank 策略同步、业务超时收紧与退出清理 |
| !27 `00d6c63895` | `ff367b9` | 逐层/整页/ReadPlan 与等待队列 DFS 预取。prefetch 与正式读取共享原生 session 引用 |
| !39 `6d68ce969a` | `1fd5633` | 未显式覆盖的探测预算从 5 秒变为 25 秒，保留配置优先级和数据 I/O 超时 |
| !45 `6c193ad8ef` | `7a441dc`、`298abb7` | 原生包能力、初始化参数和诊断端口协商。Engine 预取和恢复指标，HTTP/gRPC sidecar client 快照 |
| !45 `6c193ad8ef` | `fd2485c` | 官方 v0.5.22 的独立 Rust Router 补丁（`patches/sglang-v0.5.22-router-mr45.patch`，只在 0.5.22 线与 L4 分支上，未随本次移植进 main） |

## 部署与回退

沿用原 adapter + plugin 启动参数和普通 Mooncake 配置。确认 SGLang wheel、Mooncake wheel、Master 及 standalone daemon 的构建版本与哈希。旧包具备 range session 时可以保留 L3 路径。L4 健康、预取、ReadLayout 和 client 指标各自依赖原生能力。

- 整页读由 `--mooncake-enable-page-wise-load` 开启。会话全部命中内存时仍逐层加载。旧的 `--mooncake-page-wise-load-threshold` 参数仅用于配置兼容。
- 直连加载使用 Mooncake 会话。逐层加载优先用原生 ReadLayout，缺少相应接口或公开描述符时使用会话 range 读。原 ReadPlan 环境变量不再参与直连读取。
- 直连 Mooncake 和 UMBP 优先读取 `--unified-cache-external-linker-config`。参数支持 JSON 对象字符串或 `@文件路径`（JSON、YAML、TOML）。省略时沿用 `--hicache-storage-backend-extra-config`，分层缓存继续读取后者。
- Mooncake DFS-only 写入可在开启 Mooncake 直连时设置 `--unified-cache-external-linker-config '{"memory_replica_num":0,"dfs_replica_num":1}'`。客户端和 Master 均需支持 DFS 副本。部署时使用嵌入式客户端，关闭 standalone storage，将 global segment size 设为 0，并启用 SSD offload 与 `distributed_storage_backend`，配置共享 DFS 根目录和各进程的本地状态目录。传输和 DFS I/O 仍需缓冲区。启用健康 API 时，启动预热先验证本地 DFS 读写，预热后恢复 DFS 禁用，等待后台探测和跨 rank 策略同步。
- `--mooncake-enable-waiting-queue-dfs-prefetch` 默认关闭。适用 FCFS、PP=1、普通服务或 PD Prefill，并需支持原生会话预取和 arena。默认每 rank 8 个任务、2 个 worker，分别由 `--mooncake-waiting-queue-dfs-prefetch-max-requests` 和 `--mooncake-waiting-queue-dfs-prefetch-workers` 控制。先接受原生 on-demand L4，再打开预取。
- 已启用等待队列预取时，可设置 `SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING=1`，让支持批接口的 Store 合并已排队的请求。默认以及旧包缺少批接口时继续逐请求预取。
- 使用分布式 DFS 后端描述符 `MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=distributed_storage_backend` 时接入健康探测。可用 `--mooncake-dfs-health-probe-timeout-s` 设置探测预算。嵌套显式配置优先，其次 CLI、环境变量和默认值。在生产回退探测预算时可显式使用 5 秒。
- 分布式 DFS 的共享路径交给原生 Mooncake，插件启动时跳过本地建目录。注意力与 PP ranks 协商健康策略，DFS 读要求读写均可用。业务读写超时会立即收紧本地状态，原生策略确认由串行后台 worker 更新。
- `--enable-metrics` 启用 Engine 指标。Prometheus 抓 SGLang 的 `/metrics` 或 gRPC 的 HTTP sidecar。Master 物理读和有效消费指标从配套 Master 采集。
- Router 按 [迁移记录里的构建步骤](hcu-sglang-development.md#das-45-的独立-router-源码补丁) 在官方源码应用补丁并独立构建。可分开回退 Engine wheel、Router wheel 和兼容的 Mooncake 部署组合。

### Mooncake 包兼容

来源基线为 Community `v0.3.13.post1`、HYGON L3 `v0.3.13.post1_dev` 和 DAS L4 `v0.3.13.post1_l4`。插件根据 Store 声明和可调用接口协商功能。

| 功能 | Community / HYGON L3 | 支持对应接口的 L4 |
| --- | --- | --- |
| Store 与会话 range 读取 | 沿用原生包路径 | 沿用原生包路径 |
| 等待队列 DFS 预取 | 启动告警并关闭 | 各 rank 协商，要求 arena 可用 |
| 原生 ReadLayout | 逐层加载发现完整接口时自动使用 | 逐层加载发现完整接口时自动使用 |
| DFS 健康与访问策略 | 沿用原生包行为 | 启用原生探测与策略同步 |
| Client HTTP 指标 | 包未声明支持自动端口时关闭可选 HTTP 端点并告警 | 包声明支持时通过端口 0 自动分配 |

非默认租户和 SSD 放置参数需要包显式支持。Standalone 的 Python wheel 与 `mooncake_client` 需配套，客户端与 Master 需使用兼容的 RPC 协议。本地协商测试可用 `python -m unittest discover -s tests -p test_mooncake_package_compatibility.py` 执行。

同一插件配置可以切换兼容的 Mooncake 包。使用聚合整页读取时仍走整页路径。旧版 SGLang 调用方可以继续使用 L4 wheel 上已有的 setup、写入与会话接口；等待队列预取需要调用方接入相应 API。交付 L4 wheel 时仍须包含部署所需的原生传输修复。

## Qwen GQA/GDN 与 Flash-Next 直连布局

GQA/GDN 的 Mooncake direct linker 使用连续的 page-major K/V，支持 HCU FA 和 HND 布局，packed MTP draft 的页面在目标末层发布。Flash-Next 的 QSA/GDN 路径把索引与 K/V 存入同一对象，PLE short-conv 和 n-gram 与 GDN checkpoint 共用对象。Flash-Next 使用 PP、CP 和 DCP 均为 1 的 TP 拓扑，并关闭 MTP、ReplaySSM 与 INT8 Mamba checkpoint。

Qwen 存储键包含设备池布局摘要。新命名空间中的读写需要同一套池布局，之前命名空间写入的对象不会在新键下命中。

## 内嵌 Mooncake 客户端指标

启用 `--enable-metrics` 后，从 SGLang 的 `/metrics` 或 gRPC HTTP sidecar 抓取本机及远端 worker 的内嵌客户端指标。各 worker 通过 Mooncake 原生 `get_client_metrics()` 获取快照并向 SGLang 上报。多机部署使用 `dist_init_addr` 的主节点地址。HTTP 上报沿用服务的认证与 TLS 配置。

首次上报前，worker 会探测快照接收端，收到 HTTP 204 后开始采集和上报。启动阶段的连接错误会继续重试，超过 300 秒开始告警。认证、路由和 TLS 错误在首次出现时告警。

可选的客户端 HTTP 端点由系统分配端口，遗留的 `MOONCAKE_CLIENT_METRICS_PORT_BASE` 环境变量不再参与分配。指标增加 `mooncake_client`、`mooncake_host`、`mooncake_pid`、`mooncake_rank` 标签。`sglang:mooncake_client_up` 与 `sglang:mooncake_client_last_report_timestamp_seconds` 用于监控上报状态。独立 daemon 与 Master 的指标仍由各自入口提供。

## 等待队列 DFS 预取指标

启动 SGLang 时使用 `--enable-metrics`，从业务端口 `/metrics` 或 gRPC 的 HTTP sidecar 抓取。

| 指标 | 口径 |
| --- | --- |
| `sglang:waiting_queue_prefetch_scheduler_events_total{event}` | 批次准入尝试 `enqueued`、各 rank 均成功提交 `submitted`、跳过 `skipped` |
| `sglang:waiting_queue_prefetch_events_total{event}` | 本 rank 的任务提交 `submitted`、领取 `claimed`、就绪未领取即释放 `discarded_ready` |
| `sglang:waiting_queue_prefetch_duration_seconds{result}` | 从提交到任务结果的时间，含排队和读取，结果为 `dfs_prefetched`、`no_prefetch_needed`、`failed`、`cancelled` |
| `sglang:waiting_queue_prefetch_ready_lead_seconds` | DFS 预取就绪到请求领取的间隔 |

统计请求数时固定 TP0、PP0、CP0，保留各 DP 副本，避免重复计数。`claimed` 表示领取，实际恢复完成由 Master 的消费指标记录。提前量与 TTFT 分开测量。

### Mooncake Master 的 L4 指标

Prometheus 分别抓取 SGLang 和配套 Mooncake Master 的指标入口。支持服务汇总的 Mooncake 客户端和 Master 使用 SGLang 自动登记的 `service_endpoint`（业务 IP 和端口）归集快照。该汇总使用后台 RPC，可独立于客户端 HTTP 指标采集运行。

| Master 指标 | 口径 |
| --- | --- |
| `mooncake_master_service_l4_read_operations_total` | 实际 DFS BatchGet 批次数，按 `mode=prefetch/on_demand` 和 `result=success/failure` 划分 |
| `mooncake_master_service_l4_read_bytes_total` | 成功读取的物理字节，部分失败的批次中成功读取字节仍计入该批次的结果 |
| `mooncake_master_service_l4_read_duration_seconds` | 实际 DFS 读取耗时 |
| `mooncake_master_service_l4_restore_ranges_total` | 成功消费的数据段数，按 `mode=prefetched/on_demand` 划分 |
| `mooncake_master_service_l4_restore_bytes_total` | 完成 scatter 的有效恢复字节，按 `mode=prefetched/on_demand` 划分 |
| `mooncake_master_service_reporting_clients` | 仍在有效上报窗口内的客户端数 |

将服务地址替换为 Master 指标中的标签值，用成功恢复字节的速率计算预取覆盖率。

```promql
100 * (
  sum(rate(mooncake_master_service_l4_restore_bytes_total{service_endpoint="<sglang-ip:port>",mode="prefetched"}[5m]))
  or 0 * sum(rate(mooncake_master_service_l4_restore_bytes_total{service_endpoint="<sglang-ip:port>"}[5m]))
) / sum(rate(mooncake_master_service_l4_restore_bytes_total{service_endpoint="<sglang-ip:port>"}[5m]))
```

窗口内没有 L4 恢复时，覆盖率无有效值。解读回源变化时结合 `reporting_clients` 检查断报，并考虑后台上报和抓取延迟。物理读取量用于观察 DFS 压力，有效恢复字节用于计算覆盖率。

## 验证情况与剩余范围

本机 Windows Python 3.13 上跑了 49 项 Mooncake 相关 CPU 测试及 9 项已有 PD 退队契约测试。HTTP/gRPC 认证用例基于固定的官方 auth 模块。Rust 补丁通过官方源码应用检查，6 个 Rust 文件通过语法解析。

仓库 L0 门禁通过，18 个新增 Hook 目标都能在同一固定版本的宿主源码定位。该检查覆盖源码符号及关键字调用契约。完整的 entry-point 加载和实际运行分支仍以目标镜像的启动与命中记录为准。

当前预取通过官方 Scheduler 批次准入接入。DAS 在 forward 执行期间把请求提前拉入调度线程的 ingress 优化未接入，暂不产生 `forward_received`。官方健康接口保留已有的 heartbeat 行为。既有 plugin 的 PD drain 与 ACK 保持为状态所有者。

真实 HCU 的多 rank collective、KV 字节/模型输出、实际 DFS 与原生 wheel 组合、Rust Cargo 测试、Router wheel 和性能验证仍需要目标训练或服务容器。实测时固定模型与并行拓扑，依次验证关闭新功能、L3 恢复、L4 on-demand、L4 排队预取，以及单 rank I/O 失败和 PD 取消。
