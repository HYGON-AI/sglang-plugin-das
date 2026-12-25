# SPDX-FileCopyrightText: 2026 The GPUWorks Authors
# SPDX-License-Identifier: Apache-2.0
from hcu_sglang.models.hy4_flash.model import HYV4FlashForConditionalGeneration
from hcu_sglang.models.hy4_flash.processor_base import HYV4VLMultimodalProcessor


class HYV4FlashMultimodalProcessor(HYV4VLMultimodalProcessor):
    models = [HYV4FlashForConditionalGeneration]
    # String-content media markers are qualified only against the VL chat template.
    string_content_media_placeholders = None
