// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use axum::body::Body;
use axum::http::Request;
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults as build_policy_registry;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

#[tokio::test]
async fn forwards_whitelisted_headers_strips_others() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            ..Default::default()
        },
        observability: ObservabilityConfig::default(),
        model: ModelConfig {
            aliases: Vec::new(),
            id: "tiny".into(),
            tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
            disable_input_ids_forwarding: false,
            tokenizer: Default::default(),
            policy: PolicyKind::RoundRobin,
            decode_policy: Default::default(),
            dp_aware: false,
            dp_rank_policy: Default::default(),
            decode_dp_rank_policy: None,
            bucket_config: None,
            reorg_buckets: None,
            reorg_admission: Default::default(),
            circuit_breaker: None,
            cache_aware: None,
            sticky: None,
            affinity: None,
            fused: None,
            eligibility: None,
            sampling_overrides: Default::default(),
            default_chat_template_kwargs: Default::default(),
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec!["http://placeholder:0".into()],
        }),
        proxy: ProxyConfig::default(),
        router_inflight_load: InflightLoadConfig::default(),
    };
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    let _ = registry.add(WorkerSpec {
        id: WorkerId("w1".into()),
        url: worker.url.clone(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    });
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    let app = build_router(Arc::new(AppContext::new(
        cfg, tokenizers, proxy, registry, policies,
    )));

    let body = serde_json::to_vec(&serde_json::json!({
        "model":"tiny","messages":[{"role":"user","content":"hi"}]
    }))
    .unwrap();

    // Use a spoofed content-length that differs from the real body length so we
    // can distinguish "inbound value forwarded" from "reqwest auto-computed it".
    let spoofed_content_length = "99999";
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", "Bearer test")
        .header("x-request-id", "abc-123")
        .header("x-sgl-route-key", "k1")
        .header("x-sgl-decode-url", "http://evil.example:8000")
        .header("x-sgl-messages-stream", "1")
        .header("x-data-parallel-rank", "7")
        .header("cookie", "should-not-forward=true")
        .header("host", "example.com")
        .header("content-length", spoofed_content_length)
        .header("transfer-encoding", "chunked")
        .body(Body::from(body))
        .unwrap();
    app.oneshot(req).await.unwrap();

    let seen = worker.captured.lock().unwrap();
    // Whitelisted headers are forwarded with their inbound VALUES intact —
    // a regression that mangles, uppercases, or drops the value (e.g.,
    // forwarding the name but not the value) must fail this assertion.
    assert_eq!(
        seen.headers.get("authorization").map(String::as_str),
        Some("Bearer test"),
        "authorization must be forwarded with its inbound value verbatim",
    );
    assert_eq!(
        seen.headers.get("x-request-id").map(String::as_str),
        Some("abc-123"),
        "x-request-id must be forwarded with its inbound value verbatim",
    );
    assert_eq!(
        seen.headers.get("x-sgl-route-key").map(String::as_str),
        Some("k1"),
        "x-sgl-route-key must be forwarded with its inbound value verbatim",
    );
    for control in [
        "x-sgl-decode-url",
        "x-sgl-messages-stream",
        "x-data-parallel-rank",
    ] {
        assert!(
            !seen.headers.contains_key(control),
            "client-supplied router control header {control} must be stripped"
        );
    }
    // Cookie must be stripped.
    assert!(!seen.seen.contains("cookie"));
    // transfer-encoding is hop-by-hop and must not be forwarded (reqwest does not
    // re-add it for a regular body, so absence check is reliable here).
    assert!(
        !seen.seen.contains("transfer-encoding"),
        "transfer-encoding is hop-by-hop and must be stripped"
    );
    // content-length: the inbound spoofed value must not reach the upstream.
    // reqwest may auto-compute its own content-length for the outbound body,
    // so we assert value-inequality rather than absence.
    assert_ne!(
        seen.headers.get("content-length").map(|s| s.as_str()),
        Some(spoofed_content_length),
        "router must not forward the inbound content-length value to upstream"
    );
    // Host: the inbound value must not reach the upstream.
    let captured_host: Option<&String> = seen.headers.get("host");
    assert_ne!(
        captured_host,
        Some(&"example.com".to_string()),
        "router must not forward the inbound Host header to upstream"
    );
}

fn config_with_forward(forward: &[&str]) -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            forward_request_headers: forward.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        },
        observability: ObservabilityConfig::default(),
        model: ModelConfig {
            aliases: Vec::new(),
            id: "tiny".into(),
            tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
            disable_input_ids_forwarding: false,
            tokenizer: Default::default(),
            policy: PolicyKind::RoundRobin,
            decode_policy: Default::default(),
            dp_aware: false,
            dp_rank_policy: Default::default(),
            decode_dp_rank_policy: None,
            bucket_config: None,
            reorg_buckets: None,
            reorg_admission: Default::default(),
            circuit_breaker: None,
            cache_aware: None,
            sticky: None,
            affinity: None,
            fused: None,
            eligibility: None,
            sampling_overrides: Default::default(),
            default_chat_template_kwargs: Default::default(),
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec!["http://placeholder:0".into()],
        }),
        proxy: ProxyConfig::default(),
        router_inflight_load: InflightLoadConfig::default(),
    }
}

fn build_ctx(cfg: Config, specs: Vec<WorkerSpec>) -> Arc<AppContext> {
    let allowlist = sgl_router::server::header_utils::parse_forward_header_allowlist(
        &cfg.server.forward_request_headers,
    )
    .unwrap();
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    for spec in specs {
        let _ = registry.add(spec);
    }
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let proxy = Arc::new(
        Proxy::new(Duration::from_secs(5))
            .unwrap()
            .with_forward_request_headers(allowlist),
    );
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

fn chat_request(headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    builder
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        ))
        .unwrap()
}

async fn captured_headers(
    worker: &crate::common::mock_worker::MockWorker,
) -> std::collections::HashMap<String, String> {
    for _ in 0..400 {
        {
            let guard = worker.captured.lock().unwrap();
            if guard.last_body.is_some() {
                return guard.headers.clone();
            }
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("worker captured no request");
}

#[tokio::test]
async fn forwards_configured_headers_case_insensitively_and_strips_others() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config_with_forward(&["X-Req-Id", "x-session-id", "X-Router-Id"]);
    let app = build_router(build_ctx(
        cfg,
        vec![WorkerSpec {
            id: WorkerId("w1".into()),
            url: worker.url.clone(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        }],
    ));

    let res = app
        .oneshot(chat_request(&[
            ("x-req-id", "req-001"),
            ("x-session-id", "sess-001"),
            ("X-Router-ID", "router-001"),
            ("x-custom-header", "must-not-forward"),
            ("x-request-id", "req-001"),
        ]))
        .await
        .unwrap();
    assert_eq!(res.status(), axum::http::StatusCode::OK);
    let seen = worker.captured.lock().unwrap();
    for (name, value) in [
        ("x-req-id", "req-001"),
        ("x-session-id", "sess-001"),
        ("x-router-id", "router-001"),
        // x-req-id mirrors onto x-request-id, replacing any conflicting value.
        ("x-request-id", "req-001"),
    ] {
        assert_eq!(
            seen.headers.get(name).map(String::as_str),
            Some(value),
            "{name} must be forwarded"
        );
    }
    assert!(
        !seen.seen.contains("x-custom-header"),
        "unlisted header must not be forwarded"
    );
}

#[tokio::test]
async fn pd_forwards_configured_headers_to_both_prefill_and_decode() {
    let prefill = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let decode = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config_with_forward(&["x-req-id", "x-router-id", "x-session-id"]);
    let app = build_router(build_ctx(
        cfg,
        vec![
            WorkerSpec {
                id: WorkerId("p1".into()),
                url: prefill.url.clone(),
                mode: WorkerMode::Prefill,
                model_ids: vec![ModelId("tiny".into())],
                bootstrap_port: Some(8997),
                ..Default::default()
            },
            WorkerSpec {
                id: WorkerId("d1".into()),
                url: decode.url.clone(),
                mode: WorkerMode::Decode,
                model_ids: vec![ModelId("tiny".into())],
                ..Default::default()
            },
        ],
    ));

    let res = app
        .oneshot(chat_request(&[
            ("x-req-id", "req-pd"),
            ("x-router-id", "router-pd"),
            ("x-session-id", "sess-pd"),
            ("x-custom-header", "must-not-forward"),
        ]))
        .await
        .unwrap();
    assert_eq!(res.status(), axum::http::StatusCode::OK);

    let p_headers = captured_headers(&prefill).await;
    let d_headers = captured_headers(&decode).await;
    for name in ["x-req-id", "x-router-id", "x-session-id"] {
        assert_eq!(
            p_headers.get(name).map(String::as_str),
            Some(match name {
                "x-req-id" => "req-pd",
                "x-router-id" => "router-pd",
                _ => "sess-pd",
            }),
            "prefill must receive {name}"
        );
        assert_eq!(d_headers.get(name), p_headers.get(name), "{name} differs");
    }
    assert!(!p_headers.contains_key("x-custom-header"));
    assert!(!d_headers.contains_key("x-custom-header"));
}
