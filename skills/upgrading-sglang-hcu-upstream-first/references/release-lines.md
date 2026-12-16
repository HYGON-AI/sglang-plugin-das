# 发版线：从 main 拉出 release 线

> **用途**：上游出了新的正式 tag 之后，把 main 适配到该版本、验证通过，再拉出
> `release/sglang_v<tag>` 并留下线卡。分支用途与评审尺度见
> [治理](../../../docs/governance.md#7-分支与发版线2026-12-08-定)。

## 固定输入

目标 tag 与它的提交 SHA；两仓 main 的头；质量组最新基线镜像（按 digest 固定）；
上一条 release 线的头。缺目标 tag 或镜像时不拉线。

## 步骤

1. **环境**：镜像里的 sglang 包换成目标 tag 的上游代码（上游树检出 tag 后经
   `PYTHONPATH` 覆盖），adapter-das 与本仓都用 main 的头。镜像的基线版本与目标
   tag 不同时，在线卡的 `environment` 里写明换法。
2. **回归**：对 main 跑 L0、L1、L1.5（分层见 [CI](../../../docs/ci.md)）。适配
   修复以普通 MR 进 main，修完重跑，直到全绿；修不动的逐项写明，不带病拉线。
3. **对账**：`git cherry origin/main origin/release/<上一条线>` 列出上一条线上
   还没进 main 的修复提交，由 owner 决定挑哪些；挑完再拉线。
4. **拉线**：从 main 的头拉出 `release/sglang_v<tag>`，同笔提交线卡
   `ci/line_card.json`，`pyproject.toml` 的 sglang 依赖钉改为目标版本，包 `version`
   也改为目标版本（如 `1.0.0`）。adapter-das 同一时点从它的 main 拉同名线。
5. **main 切环境**：main 的依赖钉和线卡改为目标版本，包 `version` 改为
   `<目标版本>.dev0`；之后 main 只追最新的正式 tag。

## 线卡

`ci/line_card.json`，字段如下。`validation` 逐层如实填写，没跑的层写 `not-run`。

```json
{
  "line": "release/sglang_v1.0.0",
  "kind": "release",
  "sglang": "1.0.0",
  "upstream_ref": "v1.0.0",
  "upstream_sha": "<40 位提交号>",
  "base_image": "<仓库>/sglang:<标签>@sha256:<digest>",
  "environment": "基线镜像的 sglang 包由目标 tag 的上游代码覆盖",
  "cut_from_main": "<40 位提交号>",
  "cut_at": "2026-12-09",
  "adapter_line": "adapter-das:release/sglang_v1.0.0@<提交号>",
  "validation": {"L0": "pass", "L1": "pass", "L1.5": "pass", "L1.6": "not-run", "coverage": "not-run", "L2": "not-run"},
  "validated_at": "2026-12-09"
}
```

main 上的线卡 `kind` 是 `development`，不填 `cut_from_main`、`cut_at`、`adapter_line`。
过渡线 `release/sglang_v0.5.22` 不补线卡。

## 拉线之后

- 只收 bug 修复和不改产品行为的改动，由 reviewer 把控；修复按需挑回 main。
- 正式镜像出来后重跑一轮回归并更新线卡。全量端到端与出镜像由质量组按发版周期
  执行，结论仍按 [发版验收](release-validation.md) 记录。
- 本文件不授权创建分支、推送或发布。
