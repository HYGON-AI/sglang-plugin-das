// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Inbound client authentication (`--api-key`) and outbound credential policy.
//!
//! Three credentials stay separate:
//! * `--api-key` authenticates clients calling this router;
//! * `--worker-api-key` authenticates the router's own calls to workers;
//! * `--worker-management-api-key` protects `/workers` mutations.
//!
//! Client credentials are never forwarded when `--api-key` is set, and a
//! configured `--worker-api-key` always wins over any forwarded Authorization.

use crate::config::{ApiKey, ServerConfig};
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderMap, HeaderValue};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;
use subtle::ConstantTimeEq;

/// Routes that require the inbound client API key when `--api-key` is set.
///
/// Probes and monitoring (`/health*`, `/readyz`, `/metrics`), model metadata
/// (`/v1/models`, `/server_info`, `/model_info`), worker management (`/workers`,
/// which keeps its own management credential), internal KV snapshot bootstrap,
/// and unsupported paths stay outside this list.
pub fn requires_inbound_auth(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/responses"
            | "/v1/messages"
            | "/v1/messages/count_tokens"
            | "/generate"
            | "/v1/embeddings"
            | "/v1/classify"
            | "/v1/rerank"
            | "/v1/tokenize"
            | "/v1/detokenize"
            | "/flush_cache"
    )
}

/// Whether `headers` carry exactly one well-formed `Authorization: Bearer <key>`
/// matching `expected` in constant time.
pub fn authorized(expected: &ApiKey, headers: &HeaderMap) -> bool {
    let mut values = headers.get_all(AUTHORIZATION).iter();
    let Some(value) = values.next() else {
        return false;
    };
    // Multiple Authorization headers are ambiguous; reject them.
    if values.next().is_some() {
        return false;
    }
    let Ok(raw) = value.to_str() else {
        return false;
    };
    let Some((scheme, token)) = raw.split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return false;
    }
    token.as_bytes().ct_eq(expected.as_bytes()).unwrap_u8() == 1
}

/// Axum middleware enforcing `--api-key` on protected routes. A no-op when no
/// API key is configured.
pub async fn auth_middleware(
    State(ctx): State<Arc<AppContext>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = ctx.config.server.api_key.as_ref() else {
        return next.run(req).await;
    };
    if !requires_inbound_auth(req.uri().path()) {
        return next.run(req).await;
    }
    if authorized(expected, req.headers()) {
        return next.run(req).await;
    }
    tracing::warn!(
        path = %req.uri().path(),
        "rejected request with missing or invalid API key"
    );
    ApiError::Unauthorized.into_response()
}

/// Outbound `Authorization` for a router -> worker request.
///
/// Priority:
/// 1. `--worker-api-key` always wins;
/// 2. when inbound `--api-key` is configured, the client's Authorization (the
///    router credential) is never forwarded;
/// 3. otherwise preserve upstream passthrough behavior.
pub fn outbound_authorization<'a>(
    config: &'a ServerConfig,
    inbound: Option<&'a HeaderValue>,
) -> Option<&'a HeaderValue> {
    if let Some(auth) = config.worker_auth.as_ref() {
        Some(auth)
    } else if config.api_key.is_some() {
        None
    } else {
        inbound
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(value: &str) -> ApiKey {
        ApiKey::new(value.to_owned())
    }

    #[test]
    fn protected_paths_cover_inference_and_admin_only() {
        for path in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/generate",
            "/v1/embeddings",
            "/v1/classify",
            "/v1/rerank",
            "/v1/tokenize",
            "/v1/detokenize",
            "/flush_cache",
        ] {
            assert!(requires_inbound_auth(path), "{path} should be protected");
        }
        for path in [
            "/healthz",
            "/readyz",
            "/health",
            "/liveness",
            "/readiness",
            "/health_generate",
            "/metrics",
            "/v1/models",
            "/server_info",
            "/model_info",
            "/get_server_info",
            "/get_model_info",
            "/workers",
            "/workers/w1",
            "/internal/kv_snapshot",
            "/not/a/route",
        ] {
            assert!(!requires_inbound_auth(path), "{path} should stay public");
        }
    }

    #[test]
    fn bearer_parsing_accepts_standard_and_rejects_malformed() {
        let mut headers = HeaderMap::new();
        assert!(!authorized(&key("secret"), &headers));
        headers.insert(AUTHORIZATION, "Bearer secret".parse().unwrap());
        assert!(authorized(&key("secret"), &headers));
        headers.insert(AUTHORIZATION, "bearer secret".parse().unwrap());
        assert!(authorized(&key("secret"), &headers));
        for bad in [
            "secret",
            "Basic secret",
            "Bearer",
            "Bearer ",
            "Bearer wrong",
            "Bearer secret extra",
        ] {
            headers.insert(AUTHORIZATION, bad.parse().unwrap());
            assert!(!authorized(&key("secret"), &headers), "{bad:?}");
        }
        headers.insert(AUTHORIZATION, "Bearer secret".parse().unwrap());
        headers.append(AUTHORIZATION, "Bearer secret".parse().unwrap());
        assert!(
            !authorized(&key("secret"), &headers),
            "duplicate Authorization headers are ambiguous"
        );
    }

    #[test]
    fn api_key_debug_is_redacted() {
        let redacted = format!("{:?}", key("super-secret-value"));
        assert!(!redacted.contains("super-secret-value"));
        assert!(redacted.contains("redacted"));
    }

    #[test]
    fn outbound_authorization_priority_separates_credentials() {
        let inbound = HeaderValue::from_static("Bearer router-key");
        let worker = HeaderValue::from_static("Bearer worker-key");
        let mut config = ServerConfig::default();
        assert_eq!(
            outbound_authorization(&config, Some(&inbound)),
            Some(&inbound),
            "no configured keys keeps upstream passthrough"
        );
        config.api_key = Some(key("router-key"));
        assert_eq!(
            outbound_authorization(&config, Some(&inbound)),
            None,
            "inbound router key is never forwarded to workers"
        );
        config.worker_auth = Some(worker.clone());
        assert_eq!(
            outbound_authorization(&config, Some(&inbound)),
            Some(&worker),
            "worker key wins over inbound client authorization"
        );
    }
}
