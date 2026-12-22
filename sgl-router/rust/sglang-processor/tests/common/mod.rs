// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//! Media fixtures the repository quality gate cannot scan as binary are
//! committed as hex text (`foo.webp.hex`); see `UPSTREAM.md` section 3, item 9.

#![allow(dead_code)]

use std::path::Path;

/// The bytes of one fixture: its committed `.hex` twin when present, else the file.
pub fn media(path: &Path) -> Vec<u8> {
    let mut hex_name = path.as_os_str().to_owned();
    hex_name.push(".hex");
    let hex_path = Path::new(&hex_name);
    if hex_path.is_file() {
        return decode_hex(&std::fs::read_to_string(hex_path).unwrap());
    }
    std::fs::read(path).unwrap()
}

/// Lowercase hex digits; ASCII whitespace between them is ignored.
pub fn decode_hex(text: &str) -> Vec<u8> {
    let digits: Vec<u8> = text
        .bytes()
        .filter(|byte| !byte.is_ascii_whitespace())
        .collect();
    assert_eq!(digits.len() % 2, 0, "odd number of hex digits");
    digits
        .chunks_exact(2)
        .map(|pair| {
            let high = (pair[0] as char).to_digit(16).expect("hex digit");
            let low = (pair[1] as char).to_digit(16).expect("hex digit");
            (high << 4 | low) as u8
        })
        .collect()
}
