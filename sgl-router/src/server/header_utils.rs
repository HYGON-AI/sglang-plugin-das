// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Header forwarding whitelist and configurable `--forward-request-headers`
//! allowlist.

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use rand::Rng;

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

/// Business request ID header carrying the MaaS request id.
pub const BUSINESS_REQ_ID_HEADER: &str = "x-req-id";

/// Request-id header the SGLang engines read for their own request logs.
pub const COMPAT_REQ_ID_HEADER: &str = "x-request-id";

/// Maximum accepted length of a business request id, in bytes.
pub const MAX_BUSINESS_REQ_ID_LEN: usize = 256;

/// Why a business request id could not be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusinessReqIdError {
    TooLong,
    IllegalCharacter,
    ConflictingDuplicates,
}

impl BusinessReqIdError {
    /// Human-readable reason for `x-req-id`, safe to return to a client.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::TooLong => "x-req-id is longer than 256 bytes",
            Self::IllegalCharacter => "x-req-id must be non-empty printable ASCII (0x21-0x7e)",
            Self::ConflictingDuplicates => "request carries conflicting x-req-id headers",
        }
    }

    /// Same reason with the offending header name substituted.
    pub fn reason_for(&self, header: &str) -> String {
        self.reason().replace("x-req-id", header)
    }
}

/// Whether `value` is acceptable as a business request id: short printable
/// ASCII (0x21-0x7e) with no empty value or control characters.
pub fn is_valid_business_req_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_BUSINESS_REQ_ID_LEN
        && value.bytes().all(|b| (0x21..=0x7e).contains(&b))
}

/// Validate one request-id header, rejecting conflicting duplicates, oversized
/// values and non-printable bytes.
pub fn extract_request_id_header(
    headers: &HeaderMap,
    header: &str,
) -> Result<Option<HeaderValue>, BusinessReqIdError> {
    let mut values = headers.get_all(header).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.any(|other| other != first) {
        return Err(BusinessReqIdError::ConflictingDuplicates);
    }
    let Ok(text) = first.to_str() else {
        return Err(BusinessReqIdError::IllegalCharacter);
    };
    if text.len() > MAX_BUSINESS_REQ_ID_LEN {
        return Err(BusinessReqIdError::TooLong);
    }
    if !is_valid_business_req_id(text) {
        return Err(BusinessReqIdError::IllegalCharacter);
    }
    Ok(Some(first.clone()))
}

/// Read [`BUSINESS_REQ_ID_HEADER`] (`x-req-id`) out of inbound request headers.
/// `Ok(None)` means the header is absent and legacy behavior applies.
pub fn extract_business_req_id(
    headers: &HeaderMap,
) -> Result<Option<HeaderValue>, BusinessReqIdError> {
    extract_request_id_header(headers, BUSINESS_REQ_ID_HEADER)
}

/// Generate a request id with the production SMG shape: a path-derived prefix
/// and 24 alphanumeric characters. Used only when the caller supplied neither
/// `x-req-id` nor a configured fallback header.
pub fn generate_request_id(path: &str) -> String {
    const ALPHANUMERIC: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let prefix = if path.contains("/chat/completions") {
        "chatcmpl-"
    } else if path.contains("/completions") {
        "cmpl-"
    } else if path.contains("/generate") {
        "gnt-"
    } else if path.contains("/responses") {
        "resp-"
    } else {
        "req-"
    };
    let mut rng = rand::thread_rng();
    let suffix: String = (0..24)
        .map(|_| {
            let index = rng.gen_range(0..ALPHANUMERIC.len());
            ALPHANUMERIC[index] as char
        })
        .collect();
    format!("{prefix}{suffix}")
}

/// Read one fallback request-id header exactly as production SMG does: the
/// first header's value, with no business-id character or length validation.
/// A non-UTF-8 value is skipped; a later configured header may still answer.
fn extract_fallback_request_id(headers: &HeaderMap, header: &str) -> Option<String> {
    headers
        .get(header)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

/// Extract the business request id, mirror `x-req-id` onto `x-request-id`, and
/// validate it per the production SMG rules.
///
/// `x-req-id` is authoritative when present and overwrites `x-request-id`
/// (mirroring). Without `x-req-id`, the configured request-id headers are tried
/// in order (default `x-req-id`, `x-request-id`) and accepted as-is. Production
/// SMG validates only `x-req-id`; fallback headers are request-bookkeeping
/// values, not the MaaS business id. Returns `Ok(None)` when no request id was
/// supplied; the HTTP edge then generates one.
pub fn prepare_business_request_id(
    headers: &mut HeaderMap,
    configured: &[String],
) -> Result<Option<String>, (String, BusinessReqIdError)> {
    if let Some(id) = extract_business_req_id(headers)
        .map_err(|error| (BUSINESS_REQ_ID_HEADER.to_owned(), error))?
    {
        headers.insert(COMPAT_REQ_ID_HEADER, id.clone());
        return Ok(id.to_str().ok().map(str::to_owned));
    }
    for header in configured {
        if header.eq_ignore_ascii_case(BUSINESS_REQ_ID_HEADER) {
            continue;
        }
        if let Some(id) = extract_fallback_request_id(headers, header) {
            return Ok(Some(id));
        }
    }
    Ok(None)
}

/// Default request-id headers when `--request-id-headers` is omitted.
pub fn default_request_id_headers() -> Vec<String> {
    vec![
        BUSINESS_REQ_ID_HEADER.to_owned(),
        COMPAT_REQ_ID_HEADER.to_owned(),
    ]
}

/// Validate and normalize `--request-id-headers`. Empty input returns the
/// default list; invalid names are rejected.
pub fn parse_request_id_headers(specs: &[String]) -> Result<Vec<String>, String> {
    if specs.is_empty() {
        return Ok(default_request_id_headers());
    }
    let mut headers: Vec<String> = Vec::with_capacity(specs.len());
    for spec in specs {
        let name = HeaderName::from_bytes(spec.trim().as_bytes())
            .map_err(|e| format!("'{spec}' is not a valid HTTP header name: {e}"))?;
        let name = name.as_str().to_owned();
        if !headers.iter().any(|existing| existing == &name) {
            headers.push(name);
        }
    }
    Ok(headers)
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

    #[test]
    fn request_id_validation_matches_production_smg_rules() {
        assert!(is_valid_business_req_id("req-001"));
        assert!(is_valid_business_req_id("a"));
        assert!(is_valid_business_req_id(
            &"x".repeat(MAX_BUSINESS_REQ_ID_LEN)
        ));
        for bad in [
            "",
            "has space",
            "line\nbreak",
            "tab\there",
            "非ascii",
            &"x".repeat(MAX_BUSINESS_REQ_ID_LEN + 1),
        ] {
            assert!(!is_valid_business_req_id(bad), "{bad:?}");
        }
    }

    #[test]
    fn prepare_business_request_id_mirrors_and_validates() {
        let configured = parse_request_id_headers(&[]).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("x-req-id", "req-001".parse().unwrap());
        headers.insert("x-request-id", "different".parse().unwrap());
        assert_eq!(
            prepare_business_request_id(&mut headers, &configured).unwrap(),
            Some("req-001".to_owned())
        );
        assert_eq!(
            headers.get("x-request-id").and_then(|v| v.to_str().ok()),
            Some("req-001"),
            "x-req-id mirrors onto x-request-id and wins"
        );

        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "req-only".parse().unwrap());
        assert_eq!(
            prepare_business_request_id(&mut headers, &configured).unwrap(),
            Some("req-only".to_owned())
        );
        assert!(headers.get("x-req-id").is_none());

        let mut headers = HeaderMap::new();
        assert_eq!(
            prepare_business_request_id(&mut headers, &configured).unwrap(),
            None
        );

        let mut headers = HeaderMap::new();
        headers.append("x-req-id", "req-001".parse().unwrap());
        headers.append("x-req-id", "req-001".parse().unwrap());
        assert_eq!(
            prepare_business_request_id(&mut headers, &configured).unwrap(),
            Some("req-001".to_owned())
        );

        let mut headers = HeaderMap::new();
        headers.append("x-req-id", "req-001".parse().unwrap());
        headers.append("x-req-id", "req-002".parse().unwrap());
        assert!(matches!(
            prepare_business_request_id(&mut headers, &configured),
            Err((header, BusinessReqIdError::ConflictingDuplicates)) if header == "x-req-id"
        ));

        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "bad id".parse().unwrap());
        assert_eq!(
            prepare_business_request_id(&mut headers, &configured).unwrap(),
            Some("bad id".to_owned()),
            "fallback headers are accepted as-is, as in production SMG"
        );
        assert_eq!(
            BusinessReqIdError::TooLong.reason_for("x-request-id"),
            "x-request-id is longer than 256 bytes"
        );
    }

    #[test]
    fn protected_control_headers_cannot_be_added_by_configuration() {
        for name in [
            "x-sgl-decode-url",
            "x-data-parallel-rank",
            "x-sgl-messages-stream",
        ] {
            assert!(
                parse_forward_header_allowlist(&[name.to_string()]).is_err(),
                "{name} must not be addable through --forward-request-headers"
            );
        }
        assert!(
            should_forward_request_header_with("x-sgl-route-key", &[]),
            "ordinary x-sgl-* extensions remain forwarded"
        );
    }

    #[test]
    fn generated_request_ids_use_the_production_prefixes_and_shape() {
        for (path, prefix) in [
            ("/v1/chat/completions", "chatcmpl-"),
            ("/v1/completions", "cmpl-"),
            ("/generate", "gnt-"),
            ("/v1/responses", "resp-"),
            ("/v1/models", "req-"),
        ] {
            let id = generate_request_id(path);
            assert!(id.starts_with(prefix), "{path}: {id}");
            assert_eq!(id.len(), prefix.len() + 24, "{path}: {id}");
            assert!(
                id[prefix.len()..]
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric()),
                "{path}: {id}"
            );
        }
        assert_ne!(
            generate_request_id("/v1/chat/completions"),
            generate_request_id("/v1/chat/completions")
        );
    }

    #[test]
    fn request_id_header_config_validation() {
        assert_eq!(
            parse_request_id_headers(&[]).unwrap(),
            vec!["x-req-id".to_string(), "x-request-id".to_string()]
        );
        assert_eq!(
            parse_request_id_headers(&[
                "X-Req-Id".into(),
                "x-request-id".into(),
                "X-REQ-ID".into()
            ])
            .unwrap(),
            vec!["x-req-id".to_string(), "x-request-id".to_string()]
        );
        assert!(parse_request_id_headers(&["bad header".into()]).is_err());
    }
}
