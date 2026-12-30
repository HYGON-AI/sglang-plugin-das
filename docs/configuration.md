# 配置管理：路径、开关与运行时状态

> **本文用途**：区分工具参数、SGLang/adapter/plugin 配置的所有权，说明组合运行时的覆盖与记录规则。当前 `hcu_sglang/config.py` 与 `hcu_sglang/environ.py` 已含插件配置和注册逻辑；所有权及状态规范继续适用于当前实现。

## 1. 当前工具的路径配置

| 名称 | 含义 | 要求 |
|---|---|---|
| `REPO` | 当前方法库 | 在仓库根目录用 `pwd -P` 获取；执行 L0、工具测试和脚本的位置 |
| `OFFICIAL` | 指定 SGLang 官方工作树 | 固定 SHA；与清单工具的 official-ref 匹配 |
| `FORK` | DAS 来源树 | 审计保留 dirty；不能作为正式运行时 import 来源 |
| `PLUGIN` | 含业务实现的 plugin 树；当前实现可与 `REPO` 相同 | 当前包为 `hcu_sglang`；支持旧布局的工具按需显式选择 `--plugin-package` |
| `ARTIFACTS` | 本次审计/日志输出目录 | 建议位于 `REPO/artifacts/<task>`，不要落到来源树内 |
| `OUTPUT` | 源码回溯新输出树 | 不与任一输入相同、互为父目录或子目录 |
| `WHEEL` | 本次安装的 wheel 文件 | 安装前核对交付方 SHA256；不从旧任务目录自动选择 |
| `MODEL` / `SERVED_MODEL_NAME` | 模型目录 / 实际服务模型标识 | 按配方填写；响应校验使用服务返回的模型标识 |
| `CONTAINER` / `CONTAINER_USER` | 执行容器 / 合法的 UID:GID | 仅容器方式需要；镜像挂载内路径与宿主路径分别确认 |
| `SOURCE_ROOT` / `VLLM_SKILL_SOURCE` | 历史抽取来源根 / 原 vLLM Skill 根 | 仅来源溯源需要；JSON 中以变量占位符记录，不是工具默认路径 |

在仓库根目录准备本地配置：新建 `.env`，按上表填写本次任务需要的变量（如 `OFFICIAL`、`PLUGIN`、`ARTIFACTS`）及路径；已有 `.env` 时保留并编辑它。来源、产物和模型路径可位于任意目录，不要求互为同级。外部路径填写本机实际绝对路径，含空格的值使用引号。进入容器后按容器内可见位置配置，不能直接沿用宿主路径。

```bash
# 从当前方法库根目录执行；.env 只保存本机配置，已被 Git 忽略。
export REPO="$(pwd -P)"
test -e .env || touch .env
# 编辑 .env 后再加载；仅 source 自己维护、可信的配置文件。
set -a
. ./.env
set +a
# 按任务检查必需项，例如插件能力开发：
: "${OFFICIAL:?请在 .env 中设置官方源码路径}"
: "${PLUGIN:?请在 .env 中设置外部插件源码路径}"
: "${ARTIFACTS:?请设置本次证据目录}"
```

这些是手册中的 shell 变量，不是本库自动读取的环境变量接口。加载 `.env` 是显式操作；实际 CLI 参数以工具 `--help` 为准，设置 `PLUGIN` 不会自动启用运行时插件。只阅读文档或运行离线工具测试时无需配置外部路径。首次初始化插件只需现有官方源码与外部新工程目录；按对应指南检查所需输入。

临时安装或示例工程使用 `mktemp -d`，由系统及 `TMPDIR` 决定位置，不固定临时文件名。需要持久部署时显式指定可写安装目录。历史记录中的 `${REPO}`、`${SOURCE_ROOT}` 等是脱敏位置标识；来源清单仍保留原始版本及文件哈希，不自动解析占位符，也不把当前路径冒充历史路径。原始 ignored 运行日志保持原样，按任务单独保管。

共享文档、Skill、模板与代码不得包含个人目录、私人节点名称或固定任务临时目录。目录结构示意使用相对路径；外部输入用显式变量或 CLI 参数。操作系统接口（如 `/proc`）和标准 shebang 不属于用户目录配置。

## 2. 运行时配置所有权

### MiniMax M3.1 Flash 的 Humming W8A8 和 EP8 MegaMoE

使用 `hcu_minimax_m31` 和 SlimQuant 主模型。安装包含 `humming_gemm_dtk`、
`humming_megamoe_dtk` 的 adapter 和带 `humming.ops.hip_megamoe` 的 Humming
`feat/minimax-m3.1-flash`（核对版本 `c1972839`）。各 rank 在启动前设置相同的本端选项。
保留 `--moe-a2a-backend deepep`、`--disable-shared-experts-fusion` 和复制共享专家。

- 基础配置使用 `HCU_PLUGIN_MINIMAX_M31_DEEPEP=1`、`W8A8_SUPPORT_METHODS=3`、
  `SGLANG_W4A8_TPMOE_BACKEND=lightop`、`SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0`。
- 线性层设置 `HCU_PLUGIN_MINIMAX_M31_HUMMING=w8a8`。符合布局条件的 N32 权重仅打包一次。
  未设置或设为 `off` 时沿用原路径。加载日志含 `W8A8` 和 `packed for HIP N32`。
- 主模型第 3–59 层路由专家另设 `SGLANG_ENABLE_HUMMING_MOE=1` 和
  `SGLANG_MOE_BACKEND=humming_native`。EP8 使用 128 个专家和 Top4，草稿模型保持原路径。
  CP8 预填充另设 `X3_P_HUMMING_MEGAMOE=1`、`SGLANG_HCU_W4A8_SHARED_OVERLAP=1`。
  DP8 解码将后两项置 0。检查第 3、59 层的 `Humming Native MegaMoE` 和角色日志。
- 恢复原配置后重启所有 worker。也可以在重启前用
  `HCU_DISABLE_OPS=humming_gemm,humming_megamoe` 关闭两个实现。打包后不支持进程内切换。

### MiniMax M3.1 Flash 请求策略与校验错误

`HCU_PLUGIN_MINIMAX_M31_REQUEST_POLICY` 由plugin所有，通过 `hcu` 或
`hcu_minimax_m31` 入口注册。默认 `auto`：可信服务配置中的模型类型必须为
`minimax_m3_vl`，模型目录末级名匹配 MiniMax-M3.1-Flash，兼容大小写、下划线及后缀。
客户端 `request.model` 不参与判定。`1` 允许同模型类型的重命名目录，`0` 不注册策略，
保留当前有效的上游、adapter及前序Hook；其他值在注册时拒绝。启动前配置，不支持热撤销。

原请求校验先执行并保留其错误。策略拒绝显式关闭adaptive thinking的参数及别名，
非空 `reasoning_effort` 限于 `low/medium/high/xhigh/max`；按请求顶层、请求模板及
服务默认值的实际优先级判断，不因未生效的低优先级参数拒绝有效请求。
不重写请求、不提高生成预算，也不为其他模型增加上述限制。

同一开关控制目标模型 `/v1/chat/completions` 的Pydantic参数错误摘要。
HTTP服务启动时替换已注册的校验异常handler，保持原HTTP 400和ErrorResponse结构，
消息最多4096 UTF-8字节、16项，不序列化媒体input、ctx或整个异常。
其他API、模型及停用状态使用当前有效原handler；本保护不限制Router读取的错误体。

Worker策略无法恢复已被Router丢弃的字段；字段透传需要独立检查。
回归覆盖开关、模型准入、参数优先级、错误边界及handler安装；CPU结果不代表服务或精度验证。
维护使用 [hcu-plugin-dev](../skills/hcu-plugin-dev/SKILL.md)，输入为目标API/模型配置及
固定版本源码，输出为窄Hook、契约测试和明确的回退边界。

### MiniMax M3.1 Flash 编码媒体大小保护

编码媒体保护与分类型 URL 超时由 plugin 所有，不替换共享上游下载器。
`HCU_PLUGIN_MINIMAX_M31_MEDIA_LIMITS` 默认关闭；`auto` 仅匹配可信 MiniMax M3.1
Flash processor，`1` 支持自定义路径名但仍限制模型家族，其他值拒绝。开关在进程启动前设置。

启用后图片和视频原始编码大小分别不得超过 10 MiB 和 512 MiB，支持 bytes、严格 base64、
data URI、本地文件和 HTTP(S) 输入，并按请求使用私有临时文件。已解码数据、帧列表及预计算
结果不重复编码；媒体元数据和运行期请求属性保留。`HCU_PLUGIN_MINIMAX_M31_MEDIA_SPOOL_DIR`
必须是运营方配置的现有绝对可写目录。

远程 URL 继续执行域名、重定向、声明长度、实际长度和总下载截止时间检查。图片和视频超时
默认分别为 3 秒和 10 秒，可通过 `HCU_PLUGIN_MINIMAX_M31_IMAGE_URL_TIMEOUT_SECONDS`、
`HCU_PLUGIN_MINIMAX_M31_VIDEO_URL_TIMEOUT_SECONDS` 覆盖，显式值必须为正数、有限且不超过
300 秒；该配置不改变域名安全检查、大小限制或重试次数。

构造 Hook 只为目标 processor 添加透明提交代理，正常结束、加载错误和取消后均等待已提交
IO 完成再清理临时目录。默认关闭；CPU 契约通过不代表真实解码、并发压测、PD 服务或模型
精度验证。维护使用 [hcu-plugin-dev](../skills/hcu-plugin-dev/SKILL.md)。

### MiniMax M3.1 推测输出 reasoning 计数

`HCU_PLUGIN_MINIMAX_M31_REASONING_BUDGET=auto` 默认仅对 `minimax_m3_vl` 且目录名匹配
`MiniMax-M3.1-Flash` 的模型启用；`0` 保留原计数，`1` 允许同模型类型的重命名目录。
开关在启动前设置，通过 `hcu` 或 `hcu_minimax_m31` 两入口注册。

Scheduler 更新 reasoning 时排除超出 `max_new_tokens` 的已接受尾部；多 token 段保存轻量
checkpoint，在原 `Req.update_finish_state` 确定更早的 stop/EOS 边界后，仅用实际保留前缀
重放原计数器。不改接受输出、KV、finish 状态、HTTP usage 或生成预算。其他模型、停用状态及
未超边界路径保留当前有效原函数的参数、返回与异常。

两个窄 Hook 必须配套；计数后立即调用 finish，长度或调用顺序漂移时显式拒绝。长度、
stop-string、跨步匹配及 EOS 分别回归。CPU 源投影不代表完整 scheduler、GPU/PD 或精度验证。

### MiniMax M3.1 Mooncake 注册失败保护

`HCU_PLUGIN_MINIMAX_M31_MOONCAKE_REGISTRATION=auto` 默认按可信服务模型路径的目录末级名
匹配 `MiniMax-M3.1-Flash`，兼容大小写、下划线及后缀；客户端模型别名不参与判断。`0`
不注册保护，`1` 显式启用且不再按目录名筛选，因此不等同于其他模型已通过验证。
启动前配置，通过 `hcu` 或 `hcu_minimax_m31` 正式入口注册。

在 Mooncake 缓冲区注册入口检查批量注册返回值，仅整数零视为成功；其他返回值立即报错，
不让初始化在部分注册状态下继续。原异常不吞掉，不自动重试或补注册，不改变 region 过滤、
去重、引擎初始化、传输参数或系统 RDMA 配置。关闭时保留当前有效原函数。

这是失败闭锁，不是原生注册失败的根因修复；成功返回也不证明完整 MR 或 PD 链路正确。
维护使用 [hcu-plugin-dev](../skills/hcu-plugin-dev/SKILL.md)，输入为固定版本的 manager/engine
契约，输出为窄 Hook、返回值/异常/恢复测试和独立 PD 验证要求。


| 配置来源 | 所有者 | plugin 接入原则 |
|---|---|---|
| `SGLANG_PLUGINS` 与框架参数 | pinned SGLang | 按该版本 loader/CLI 语义使用 |
| SGLang 自有 `Envs` / typed descriptor | pinned SGLang | 有对应 API 时使用 `.get()` / `.override()`，不在 Hook 中散落重复解析 |
| adapter 的配置/快关 | adapter | 引用其固定版本手册；不复制同名注册表或改写它的默认值 |
| plugin 自有能力开关 | plugin 实现 | 集中定义、记录类型/默认/支持条件，独立命名并可诊断 |
| NCCL / driver / launcher / OS 变量 | 外部依赖或部署 | 按所有者的接口消费，不擅自改变语义 |

本仓 `hcu_sglang` 已包含来源插件的配置开关和 `hcu` 入口；具体以当前代码为准，不假定存在统一的 `HCU_DISABLE_OPS` 或额外配置服务。

## 3. 新增配置的设计检查

| 检查项 | 要给出的答案 |
|---|---|
| 名称与类型 | 谁拥有；布尔/枚举/数值/字符串，取值范围是什么 |
| 默认与覆盖 | 未设置、显式设置和不支持环境下分别采用什么；显式用户值优先，非法或不支持值给出可诊断结果 |
| 生效阶段 | import 前、进程初始化、请求级还是 forward 级；修改后是否需重启 |
| 依赖与组合 | 需要哪个 adapter/vendor/official 版本；另一个仓是否影响同一状态 |
| 观察与回退 | 日志如何显示最终值、来源和选中路径；停用后回到哪条有效基线 |
| 测试 | 默认、显式覆盖、不支持/缺依赖、进程传播与恢复是否覆盖 |

优先用一个含义明确的配置，不增加彼此冲突的多个布尔项。使用目标版本实际存在的 API；不能因为 DAS Skill 讲了 RuntimeContext 就假定旧 official 也具备同名接口。

## 4. 配置与状态分层

```mermaid
flowchart LR
    E[启动参数与环境] --> C[解析后的进程配置]
    C --> R[资源/stream/buffer 生命周期]
    R --> F[请求与 per-forward 状态]
```

配置、进程资源和每步状态分开。融合 KV 写入标记属于 batch/layer 的生命周期，不放模块全局跨请求复用；Graph 的动态输入不能只在 Python capture 时赋值。若 pinned 版本有 publish/override 机制，按其生命周期写入并记录来源。

平台判定也有所有权：adapter 可能向 SGLang 暴露 CUDA 语义，而真实 torch/编译器仍是 HIP。plugin 的硬件能力判定应使用足够直接且被验证的设备/依赖信息，不能只凭某个 SGLang `is_cuda()` 推断物理设备与 vendor 符号。

V3 的外部运行时输出实际引入 `HCU_PLUGIN_MINIMAX_OPT`，由 `--minimax-opt` 在构造配置前设置并继承给 worker；在 ServerArgs 上仅提供兼容读取，不写冻结记录。该接口最初属于外部 runtime 0.3.0，当前迁入实现见 `hcu_sglang/config.py`；历史行为与验收边界见 [V3 手册](v3-runtime-validation.md)。

官方配置记录可能是 msgspec Struct，不要仅靠 dataclasses.is_dataclass 判断；使用 pinned 版本的 `arg_utils.is_record`/record_fields。CLI 解析后还要 resolve_once 才算完成配置解析。

### 当前 custom all-reduce 参数

当前 HCU 插件提供 `--custom-all-reduce-backend {auto,native,aiter,off}`，默认 `auto`。官方0.5.22的原始 ServerArgs/comm记录没有该字段，插件在 CLI 构造原始记录之前消费参数，并用内部 `HCU_PLUGIN_CUSTOM_ALL_REDUCE_BACKEND` 继承到 worker；不向冻结输入或 `get_exec().comm` 补写属性。直接构造官方 `ServerArgs(custom_all_reduce_backend=...)` 不是已支持接口；程序化调用应在初始化 engine 前使用 `hcu_sglang.config.configure_custom_all_reduce_backend(value)`。

| 规则 | 实际行为 |
|---|---|
| 优先级 | 官方解析后的 `disable_custom_all_reduce=True` 强制 `off`；否则保持显式后端；HCU上 `auto` 且 legacy `SGLANG_USE_AITER_AR=1` 按DAS提升为 `aiter` |
| 生效阶段 | 每个 worker 的官方 distributed bootstrap 先设置原有 flags，再将插件解析结果交给组工厂；一个进程对应一个活动 engine 配置 |
| 组覆盖 | world组始终 `off`；model-parallel组默认取解析结果；显式组级参数优先，不修改其他组成员定义 |
| strict-Fabric | `aiter` + `AITER_AR_TRANSPORT=fabric` 时构造异常原样抛出，disabled communicator 明确拒绝；不静默回落成 RCCL |
| QuickAllReduce | 保留DAS的独立 `SGLANG_USE_QUICK_CUSTOM_ALLREDUCE` 门控；Fabric/auto transport 不并建 IPC QuickAllReduce |
| 原配方别名 | `--nsa-prefill-backend` / `--nsa-decode-backend` 使用原 deprecated alias action，写入当前 DSA 字段，未指定时不覆盖 canonical 默认值 |

后端初始化日志记录 requested/selected transport、disabled、ranks与world size。参数解析通过不代表 communicator 初始化或模型正确；IPC、Fabric、Graph及各组拓扑分别验收，见[开发记录](hcu-sglang-development.md)。

### MiniMax Mori 共享专家激活与量化

`HCU_MORI_SHARED_OAI_INT8` 默认为 `0`。各进程在构造 Mori dispatcher 时读取，
设为 `1` 后尝试使用 LightOp 的连续 SwiGLU-OAI 与逐行 INT8 融合算子。
Prefill 需要 normal 和 `HCU_MORI_PREFILL_SHARED_OVERLAP=1`。
Decode 需要 low_latency、`HCU_MORI_SPLIT_LL=1` 和已启用的共享专家重叠。
两个进程可分别设置。`HCU_MORI_SHARED_OAI_INT8_MIN_ROWS` 是每卡每次调用的
最少输入行数，使用正整数，默认 16。设为 1 可对照全部非空批次。
以日志中 `HCU Mori Prefill` 或 `HCU Mori Decode` 的
`shared expert uses LightOp OAI INT8 quantization` 确认成功调用。
该选项不改变路由专家的量化配置。移除开关并重启对应服务即可恢复原路径。

### MiniMax MoE 路由精度回放

`hcu_minimax_m31` 的 `SGLANG_MINIMAX_BATCH_INVARIANT_ROUTER` 缺省为 `0`。
启动前显式设置 `1` 会启用固定归约布局。
支持 gfx938 上连续的同设备 BF16 路由输入，隐藏宽度为 6144，专家数为 128。
各 worker 在注册 Hook 时读取此开关，覆盖符合条件的大小批次。

缺省配置和显式设置 `0` 都按原配置选择路由。
当 `SGLANG_OPT_USE_MINIMAX_ROUTER_GEMV=1` 时使用此前的 GEMV 优化路径。

## 5. 变更与排障记录

每次配置改动同步默认值说明、支持范围、测试与启动日志示例。发生冲突时先列出“原始值 → 解析值 → 最终值 → 实际分支命中”，再修改实现。验证模板见 [validation-record](../templates/validation-record.md)，详细状态约束见开发 Skill 的 [runtime-and-env](../skills/hcu-plugin-dev/references/runtime-and-env.md)。
