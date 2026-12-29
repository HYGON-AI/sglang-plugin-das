#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Encode the media fixtures the repository quality gate cannot scan as binary.

The generator scripts write `webp`/`bmp`/`webm`/`mp4`/`f32le` files. Git keeps
those as lowercase hex text, `<name>.hex` (see `UPSTREAM.md` section 3, item 9),
and the tests decode them. Run this after regenerating any of them.

Usage:
    python tests/scripts/encode_media_fixtures.py
"""

from pathlib import Path

BYTES_PER_LINE = 64
PATTERNS = (
    "mm_parity/images/*.webp",
    "mm_parity/images/*.bmp",
    "mm_parity/videos/*.webm",
    "mm_parity/videos/*.mp4",
    "audio_parity/*.f32le",
)


def main() -> None:
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    for pattern in PATTERNS:
        for source in sorted(fixtures.glob(pattern)):
            data = source.read_bytes()
            chunks = range(0, len(data), BYTES_PER_LINE)
            lines = [data[i : i + BYTES_PER_LINE].hex() for i in chunks]
            text = "\n".join(lines) + "\n"
            target = source.with_name(source.name + ".hex")
            target.write_bytes(text.encode("ascii"))
            print(f"{target.relative_to(fixtures)}: {len(data)} bytes")


if __name__ == "__main__":
    main()
