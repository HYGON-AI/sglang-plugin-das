# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from hcu_sglang import recipes


def apply_qwen4_serve_defaults(argv=None):
    return recipes.apply(argv=argv, restart=argv is None)
