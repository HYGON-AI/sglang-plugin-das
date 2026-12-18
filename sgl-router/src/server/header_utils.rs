// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Header forwarding whitelist and configurable `--forward-request-headers`
//! allowlist.

use axum::http::HeaderName;

fn builtin_should_forward_request_header(name: &str) -> bool {
    const REQUEST_ID_PREFIX: &str = "x-request-id-";
    name.eq_ignore_ascii_case("authorization")
        || name.eq_ignore_ascii_case("x-request-id")
        || name.eq_ignore_ascii_case("x-correlation-id")
        || name.eq_ignore_ascii_case("traceparent")
        || name.eq_ignore_ascii_case("tracestate")
        // Set by `--dp-aware`; chat dispatch strips the client's copy.
        || name.eq_ignore_ascii_case("x-data-parallel-rank")
        || name
            .get(..REQUEST_ID_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(REQUEST_ID_PREFIX))
        || name
            .get(..6)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("x-sgl-"))
        // SGLang response extensions (`x-sglext-return-input-ids`, ...), which
        // the engine reads on requests the router passes through.
        || name
            .get(..9)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("x-sglext-"))
}

/// True if a request header from the inbound client should be forwarded
/// to the upstream worker under the built-in rules.
pub fn should_forward_request_header(name: &HeaderName) -> bool {
    builtin_should_forward_request_header(name.as_str())
}

/// Protocol/framing headers and router-internal control headers that the
/// `--forward-request-headers` allowlist may never add.
pub const PROTECTED_FORWARD_HEADERS: &[&str] = &[
    "host",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "content-encoding",
    "content-type",
    "x-sgl-decode-url",
    "x-data-parallel-rank",
    "x-sgl-messages-stream",
];

/// Parse and validate `--forward-request-headers`.
///
/// Names are returned lower-cased (HTTP header names are case-insensitive).
/// Invalid names and protected headers are errors so a misconfiguration fails
/// at startup instead of silently forwarding nothing.
pub fn parse_forward_header_allowlist(specs: &[String]) -> Result<Vec<HeaderName>, String> {
    let mut allowed: Vec<HeaderName> = Vec::with_capacity(specs.len());
    for spec in specs {
        let name = HeaderName::from_bytes(spec.trim().as_bytes())
            .map_err(|e| format!("'{spec}' is not a valid HTTP header name: {e}"))?;
        if PROTECTED_FORWARD_HEADERS
            .iter()
            .any(|protected| name.as_str().eq_ignore_ascii_case(protected))
        {
            return Err(format!(
                "'{name}' is a protected protocol or router control header and cannot be forwarded"
            ));
        }
        if !allowed.iter().any(|existing| existing == &name) {
            allowed.push(name);
        }
    }
    Ok(allowed)
}

/// [`should_forward_request_header`] extended with the operator-configured
/// allowlist. Built-in rules are evaluated first and are not configurable, so
/// enabling an allowance only ever adds headers, never removes one.
#[inline]
pub fn should_forward_request_header_with(name: &str, extra: &[HeaderName]) -> bool {
    if builtin_should_forward_request_header(name) {
        return true;
    }
    if PROTECTED_FORWARD_HEADERS
        .iter()
        .any(|protected| name.eq_ignore_ascii_case(protected))
    {
        return false;
    }
    extra
        .iter()
        .any(|allowed| allowed.as_str().eq_ignore_ascii_case(name))
}

/// Build the effective allowlist from configuration. Startup validation already
/// rejects bad lists; a failure here can only come from a programmatically
/// built config, which drops the extras with a warning instead of failing.
pub fn forward_header_allowlist_from_config(specs: &[String]) -> Vec<HeaderName> {
    match parse_forward_header_allowlist(specs) {
        Ok(allowed) => allowed,
        Err(reason) => {
            tracing::warn!("ignoring configured forward request headers: {reason}");
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderName;

    #[test]
    fn whitelist_basics() {
        // Whitelisted headers
        assert!(should_forward_request_header(&HeaderName::from_static(
            "authorization"
        )));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "x-request-id"
        )));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "x-correlation-id"
        )));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "traceparent"
        )));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "tracestate"
        )));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "x-sgl-route-key"
        )));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "x-request-id-extra"
        )));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "x-sglext-return-input-ids"
        )));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "x-sglext-return-output-ids"
        )));

        // Stripped headers
        assert!(!should_forward_request_header(&HeaderName::from_static(
            "host"
        )));
        assert!(!should_forward_request_header(&HeaderName::from_static(
            "content-length"
        )));
        assert!(!should_forward_request_header(&HeaderName::from_static(
            "cookie"
        )));
        assert!(!should_forward_request_header(&HeaderName::from_static(
            "connection"
        )));
        assert!(!should_forward_request_header(&HeaderName::from_static(
            "transfer-encoding"
        )));
    }

    /// Prefix-match negatives: names that LOOK similar to `x-request-id-*`
    /// or `x-sgl-*` but must NOT be forwarded. Guards against a future
    /// regression that loosens the rule (e.g., a `contains` instead of
    /// `starts_with`, or a missing hyphen anchor).
    #[test]
    fn whitelist_prefix_negatives() {
        // `x-request-id` itself is an exact match and MUST forward —
        // pin this so a future "tighten prefix to require trailing hyphen"
        // refactor doesn't silently drop the canonical name.
        assert!(
            should_forward_request_header(&HeaderName::from_static("x-request-id")),
            "x-request-id (exact match) must forward",
        );

        // No trailing hyphen between `id` and the suffix: not a child of
        // `x-request-id-*`, must NOT forward.
        assert!(
            !should_forward_request_header(&HeaderName::from_static("x-request-id2")),
            "x-request-id2 (no hyphen separator) must not forward",
        );
        assert!(
            !should_forward_request_header(&HeaderName::from_static("x-request-idfoo")),
            "x-request-idfoo (no hyphen separator) must not forward",
        );

        // Typo of the `x-sgl-` prefix (missing 'l'): must NOT forward.
        assert!(
            !should_forward_request_header(&HeaderName::from_static("x-sg-foo")),
            "x-sg-foo (typo of x-sgl-) must not forward",
        );

        // Extra leading character: `xx-request-id-foo` does not start with
        // `x-request-id-`, must NOT forward.
        assert!(
            !should_forward_request_header(&HeaderName::from_static("xx-request-id-foo")),
            "xx-request-id-foo (extra leading char) must not forward",
        );
        // Same shape for the x-sgl- family.
        assert!(
            !should_forward_request_header(&HeaderName::from_static("xx-sgl-foo")),
            "xx-sgl-foo (extra leading char) must not forward",
        );

        // Substring-but-not-prefix: must NOT forward (guards against a
        // `contains`-based regression).
        assert!(
            !should_forward_request_header(&HeaderName::from_static("foo-x-sgl-bar")),
            "foo-x-sgl-bar (substring, not prefix) must not forward",
        );
        // `x-sglext` with no hyphen after it is not in the family.
        assert!(
            !should_forward_request_header(&HeaderName::from_static("x-sglextra")),
            "x-sglextra (no hyphen after x-sglext) must not forward",
        );
    }

    #[test]
    fn parse_forward_header_allowlist_normalizes_case_and_dedupes() {
        let specs = vec![
            "X-Req-Id".to_string(),
            "x-router-id".to_string(),
            "X-Router-Id".to_string(),
            " x-session-id ".to_string(),
        ];
        let allowed = parse_forward_header_allowlist(&specs).unwrap();
        assert_eq!(
            allowed.iter().map(HeaderName::as_str).collect::<Vec<_>>(),
            vec!["x-req-id", "x-router-id", "x-session-id"]
        );
    }

    #[test]
    fn parse_forward_header_allowlist_rejects_protected_and_invalid_names() {
        for blocked in [
            "Host",
            "content-length",
            "Connection",
            "transfer-encoding",
            "content-type",
            "x-sgl-decode-url",
            "x-sgl-messages-stream",
        ] {
            let err = parse_forward_header_allowlist(&[blocked.to_string()])
                .expect_err("protected header should be rejected");
            assert!(err.contains("cannot be forwarded"), "{blocked}: {err}");
        }
        for bad in ["bad header", "x-header:", "", "x-he(ader)"] {
            assert!(parse_forward_header_allowlist(&[bad.to_string()]).is_err());
        }
        assert!(parse_forward_header_allowlist(&[]).unwrap().is_empty());
    }

    #[test]
    fn forward_with_keeps_builtin_rules_and_adds_allowlist_case_insensitively() {
        let extra =
            parse_forward_header_allowlist(&["x-req-id".to_string(), "X-Session-Id".to_string()])
                .unwrap();
        for name in [
            "authorization",
            "x-request-id",
            "traceparent",
            "tracestate",
            "x-request-id-span",
            "x-req-id",
            "X-Req-Id",
            "x-session-id",
            "X-SESSION-ID",
        ] {
            assert!(should_forward_request_header_with(name, &extra), "{name}");
        }
        for name in ["x-custom-header", "cookie", "host", "content-type"] {
            assert!(
                !should_forward_request_header_with(name, &extra),
                "{name} must stay blocked"
            );
        }
        assert!(
            !should_forward_request_header_with("x-req-id", &[]),
            "empty allowlist keeps legacy behavior"
        );
    }
}
