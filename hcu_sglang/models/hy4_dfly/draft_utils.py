# SPDX-FileCopyrightText: 2026 The GPUWorks Authors
# SPDX-License-Identifier: Apache-2.0

import torch


def split_dfly_drafts_for_verify(
    *, bonus_tokens: torch.Tensor, draft_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``[bs, N + 1]`` accept candidates and the flat verify input ids.

    Inactive drafts are -1. They stay -1 in the candidates, so no target
    prediction can accept them, and become 0 in the verify input, which the
    target embedding can read.
    """
    candidates = torch.cat(
        [bonus_tokens.to(torch.int64)[:, None], draft_tokens.to(torch.int64)], dim=1
    )
    return candidates, candidates.clamp(min=0).flatten()
