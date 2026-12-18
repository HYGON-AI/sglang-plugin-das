// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Business request ID extraction, mirroring, validation and concurrency.

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::response::Json;
use axum::routing::post;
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
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tower::ServiceExt;

fn config(forward: &[&str], request_id_headers: Option<&[&str]>) -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            forward_request_headers: forward.iter().map(|s| s.to_string()).collect(),
            request_id_headers: request_id_headers
                .map(|headers| headers.iter().map(|s| s.to_string()).collect())
                .unwrap_or_else(sgl_router::server::header_utils::default_request_id_headers),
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

fn build_ctx(cfg: Config, worker_url: &str) -> Arc<AppContext> {
    let allowlist = sgl_router::server::header_utils::parse_forward_header_allowlist(
        &cfg.server.forward_request_headers,
    )
    .unwrap();
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    let _ = registry.add(WorkerSpec {
        id: WorkerId("w1".into()),
        url: worker_url.to_string(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    });
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let proxy = Arc::new(
        Proxy::new(Duration::from_secs(5))
            .unwrap()
            .with_forward_request_headers(allowlist),
    );
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

fn request(headers: &[(&str, &str)]) -> Request<Body> {
    let body = serde_json::to_vec(&serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .unwrap();
    let mut req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    for (name, value) in headers {
        req.headers_mut().append(
            axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            axum::http::HeaderValue::from_str(value).unwrap(),
        );
    }
    req
}

async fn send_with_headers(
    app: &axum::Router,
    headers: &[(&str, &str)],
) -> (StatusCode, HeaderMap, String) {
    let res = app.clone().oneshot(request(headers)).await.unwrap();
    let status = res.status();
    let response_headers = res.headers().clone();
    let body = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    (
        status,
        response_headers,
        String::from_utf8_lossy(&body).into_owned(),
    )
}

async fn send(app: &axum::Router, headers: &[(&str, &str)]) -> (StatusCode, String) {
    let (status, _, body) = send_with_headers(app, headers).await;
    (status, body)
}

#[tokio::test]
async fn x_req_id_is_mirrored_and_forwarded_to_worker() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(&["x-req-id", "x-session-id"], None);
    let app = build_router(build_ctx(cfg, &worker.url));

    let (status, body) = send(
        &app,
        &[
            ("x-req-id", "req-001"),
            ("x-session-id", "sess-001"),
            ("x-custom-header", "not-forwarded"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let seen = worker.captured.lock().unwrap();
    assert_eq!(
        seen.headers.get("x-req-id").map(String::as_str),
        Some("req-001")
    );
    assert_eq!(
        seen.headers.get("x-request-id").map(String::as_str),
        Some("req-001"),
        "x-req-id must mirror onto x-request-id"
    );
    assert_eq!(
        seen.headers.get("x-session-id").map(String::as_str),
        Some("sess-001")
    );
    assert!(!seen.seen.contains("x-custom-header"));
}

#[tokio::test]
async fn x_request_id_alone_is_accepted_and_conflict_rules_follow_smg() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(&["x-req-id", "x-request-id"], None);
    let app = build_router(build_ctx(cfg, &worker.url));

    // Only x-request-id.
    let (status, body) = send(&app, &[("x-request-id", "rid-only")]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    {
        let seen = worker.captured.lock().unwrap();
        assert_eq!(
            seen.headers.get("x-request-id").map(String::as_str),
            Some("rid-only")
        );
        assert!(!seen.headers.contains_key("x-req-id"));
    }

    // Both present and equal.
    let (status, body) = send(
        &app,
        &[("x-req-id", "req-same"), ("x-request-id", "req-same")],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    {
        let seen = worker.captured.lock().unwrap();
        assert_eq!(
            seen.headers.get("x-request-id").map(String::as_str),
            Some("req-same")
        );
        assert_eq!(
            seen.headers.get("x-req-id").map(String::as_str),
            Some("req-same")
        );
    }

    // Both present but different: production SMG treats x-req-id as
    // authoritative and mirrors it over x-request-id.
    let (status, body) = send(
        &app,
        &[("x-req-id", "req-wins"), ("x-request-id", "req-loses")],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let seen = worker.captured.lock().unwrap();
    assert_eq!(
        seen.headers.get("x-req-id").map(String::as_str),
        Some("req-wins")
    );
    assert_eq!(
        seen.headers.get("x-request-id").map(String::as_str),
        Some("req-wins"),
        "x-req-id overwrites conflicting x-request-id"
    );
}

#[tokio::test]
async fn identical_duplicate_x_req_id_is_accepted() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(&["x-req-id"], None);
    let app = build_router(build_ctx(cfg, &worker.url));
    let (status, body) = send(&app, &[("x-req-id", "req-dup"), ("x-req-id", "req-dup")]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        worker
            .captured
            .lock()
            .unwrap()
            .headers
            .get("x-request-id")
            .map(String::as_str),
        Some("req-dup")
    );
}

#[tokio::test]
async fn invalid_or_conflicting_business_request_id_is_rejected_before_worker() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(&["x-req-id"], None);
    let app = build_router(build_ctx(cfg, &worker.url));

    let long = "x".repeat(257);
    let cases: Vec<Vec<(&str, &str)>> = vec![
        vec![("x-req-id", "req-a"), ("x-req-id", "req-b")],
        vec![("x-req-id", "has space")],
        vec![("x-req-id", long.as_str())],
    ];
    for headers in cases {
        let (status, body) = send(&app, &headers).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{headers:?}: {body}");
        assert!(body.contains("invalid_business_request_id"), "{body}");
        assert!(
            worker.captured.lock().unwrap().last_body.is_none(),
            "invalid request id must not reach the worker: {headers:?}"
        );
    }
}

#[tokio::test]
async fn invalid_fallback_header_is_not_a_business_id_error() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(&["x-req-id"], None);
    let app = build_router(build_ctx(cfg, &worker.url));

    // Production SMG validates only x-req-id. A fallback x-request-id is
    // bookkeeping, not the MaaS business id, and must pass through untouched.
    let (status, headers, body) = send_with_headers(&app, &[("x-request-id", "has space")]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        headers.get("x-request-id").and_then(|v| v.to_str().ok()),
        Some("has space"),
        "the response echoes the supplied fallback id"
    );
    assert_eq!(
        worker
            .captured
            .lock()
            .unwrap()
            .headers
            .get("x-request-id")
            .map(String::as_str),
        Some("has space")
    );
}

#[tokio::test]
async fn missing_request_id_is_generated_forwarded_and_echoed() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(&[], None);
    let app = build_router(build_ctx(cfg, &worker.url));
    let (status, headers, body) = send_with_headers(&app, &[]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let generated = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .expect("a generated request id must be echoed");
    assert!(
        generated.starts_with("chatcmpl-"),
        "chat path must use the production chatcmpl prefix: {generated}"
    );
    assert_eq!(generated.len(), "chatcmpl-".len() + 24);
    assert!(
        generated["chatcmpl-".len()..]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric()),
        "generated suffix must be alphanumeric: {generated}"
    );
    let seen = worker.captured.lock().unwrap();
    assert_eq!(
        seen.headers.get("x-request-id").map(String::as_str),
        Some(generated),
        "the generated id must reach the worker so P/D logs join"
    );
    assert!(!seen.headers.contains_key("x-req-id"));
}

#[tokio::test]
async fn generated_request_id_is_echoed_on_streaming_and_401() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![
        "data: {\"id\":\"chatcmpl-test\",\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let cfg = config(&[], None);
    let app = build_router(build_ctx(cfg, &worker.url));

    let body = serde_json::to_vec(&serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
    }))
    .unwrap();
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let stream_id = res
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .expect("streaming response must carry the generated request id")
        .to_owned();
    assert!(stream_id.starts_with("chatcmpl-"));

    // A 401 is produced after the access-log middleware minted/echoed the id.
    let mut cfg = config(&[], None);
    cfg.server.api_key = Some(sgl_router::config::ApiKey::new("router-secret".into()));
    let app = build_router(build_ctx(cfg, &worker.url));
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    let unauthorized_id = res
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .expect("401 response must carry a request id");
    assert!(unauthorized_id.starts_with("chatcmpl-"));
}

#[tokio::test]
async fn configured_request_id_headers_are_used_for_fallback() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(&["x-correlation-id"], Some(&["x-correlation-id"]));
    let app = build_router(build_ctx(cfg, &worker.url));
    let (status, body) = send(&app, &[("x-correlation-id", "corr-001")]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        worker
            .captured
            .lock()
            .unwrap()
            .headers
            .get("x-correlation-id")
            .map(String::as_str),
        Some("corr-001")
    );
    // Not in the configured list, so invalid x-request-id is not treated as a
    // business id here (it is still forwarded by the built-in whitelist).
    let (status, body) = send(&app, &[("x-request-id", "has space")]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<HashMap<String, String>>>>);

async fn recording_worker() -> (String, Recorder) {
    let recorder = Recorder::default();
    async fn chat(State(rec): State<Recorder>, headers: HeaderMap) -> Json<serde_json::Value> {
        let mut seen = HashMap::new();
        for (name, value) in headers.iter() {
            if let Ok(value) = value.to_str() {
                seen.insert(name.as_str().to_owned(), value.to_owned());
            }
        }
        rec.0.lock().unwrap().push(seen);
        Json(serde_json::json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": "tiny",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }]
        }))
    }
    let app = axum::Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(recorder.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, recorder)
}

#[tokio::test]
async fn concurrent_requests_do_not_mix_business_request_ids() {
    let (url, recorder) = recording_worker().await;
    let cfg = config(&["x-req-id"], None);
    let app = build_router(build_ctx(cfg, &url));

    let mut tasks = Vec::new();
    for i in 0..24 {
        let app = app.clone();
        let id = format!("req-concurrent-{i}");
        tasks.push(tokio::spawn(async move {
            let (status, body) = send(&app, &[("x-req-id", id.as_str())]).await;
            assert_eq!(status, StatusCode::OK, "{body}");
        }));
    }
    for task in tasks {
        task.await.unwrap();
    }

    let recorded = recorder.0.lock().unwrap();
    assert_eq!(recorded.len(), 24);
    let mut seen_ids = std::collections::HashSet::new();
    for headers in recorded.iter() {
        let req_id = headers.get("x-req-id").expect("x-req-id forwarded");
        let compat = headers
            .get("x-request-id")
            .expect("mirrored x-request-id forwarded");
        assert_eq!(req_id, compat, "mirror must match for every request");
        assert!(seen_ids.insert(req_id.clone()), "duplicate id {req_id}");
    }
    assert_eq!(seen_ids.len(), 24);
}

#[tokio::test]
async fn concurrent_generated_request_ids_are_unique_and_match_forwarded_ids() {
    let (url, recorder) = recording_worker().await;
    let cfg = config(&[], None);
    let app = build_router(build_ctx(cfg, &url));

    let mut tasks = Vec::new();
    for _ in 0..32 {
        let app = app.clone();
        tasks.push(tokio::spawn(async move {
            let (status, headers, body) = send_with_headers(&app, &[]).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            headers
                .get("x-request-id")
                .and_then(|v| v.to_str().ok())
                .expect("generated id echoed")
                .to_owned()
        }));
    }
    let mut generated = std::collections::HashSet::new();
    for task in tasks {
        assert!(
            generated.insert(task.await.unwrap()),
            "duplicate generated id"
        );
    }
    assert_eq!(generated.len(), 32);

    let recorded = recorder.0.lock().unwrap();
    assert_eq!(recorded.len(), 32);
    let forwarded: std::collections::HashSet<String> = recorded
        .iter()
        .map(|headers| {
            headers
                .get("x-request-id")
                .expect("generated id forwarded")
                .clone()
        })
        .collect();
    assert_eq!(
        forwarded, generated,
        "every response id must match the id the worker saw"
    );
}
