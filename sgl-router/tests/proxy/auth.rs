// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Inbound `--api-key` authentication and outbound worker credential separation.

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use sgl_router::config::{
    ApiKey, Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig,
    PolicyKind, ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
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

fn config(api_key: Option<&str>, worker_api_key: Option<&str>) -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            api_key: api_key.map(|key| ApiKey::new(key.to_owned())),
            worker_auth: worker_api_key.map(|key| format!("Bearer {key}").parse().unwrap()),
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
            .with_worker_auth(cfg.server.worker_auth.clone())
            .with_inbound_api_key(cfg.server.api_key.is_some()),
    );
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

fn chat_request(auth: Option<&str>) -> Request<Body> {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json");
    if let Some(auth) = auth {
        builder = builder.header(header::AUTHORIZATION, auth);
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

#[tokio::test]
async fn inbound_api_key_guards_inference_routes() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(Some("router-secret"), None);
    let app = build_router(build_ctx(cfg, &worker.url));

    for auth in [
        None,
        Some("Bearer wrong"),
        Some("Basic router-secret"),
        Some("Bearer "),
    ] {
        let res = app.clone().oneshot(chat_request(auth)).await.unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED, "auth={auth:?}");
        assert_eq!(
            res.headers()
                .get(header::WWW_AUTHENTICATE)
                .map(|v| v.to_str().unwrap()),
            Some("Bearer")
        );
        assert_eq!(
            res.headers()
                .get("x-router-error-code")
                .map(|v| v.to_str().unwrap()),
            Some("unauthorized")
        );
        let body = axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(
            !text.contains("router-secret"),
            "body leaked API key: {text}"
        );
        assert!(
            worker.captured.lock().unwrap().last_body.is_none(),
            "unauthenticated request must not reach the worker"
        );
    }

    let res = app
        .clone()
        .oneshot(chat_request(Some("Bearer router-secret")))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    {
        let seen = worker.captured.lock().unwrap();
        assert!(
            !seen.headers.contains_key("authorization"),
            "inbound router key must not be forwarded to the worker"
        );
        assert!(
            !seen.seen.contains("router-secret"),
            "router key must never appear in forwarded headers"
        );
    }

    // Streaming is protected the same way and succeeds with the right key.
    let stream_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header(header::AUTHORIZATION, "Bearer router-secret")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(stream_req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
}

#[tokio::test]
async fn probes_metrics_models_and_worker_routes_are_not_blocked_by_inbound_auth() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(Some("router-secret"), None);
    let app = build_router(build_ctx(cfg, &worker.url));

    for path in [
        "/healthz",
        "/readyz",
        "/health",
        "/metrics",
        "/v1/models",
        "/server_info",
        "/model_info",
        "/health_generate",
        "/workers",
        "/internal/kv_snapshot",
    ] {
        let req = Request::builder()
            .method("GET")
            .uri(path)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_ne!(
            res.status(),
            StatusCode::UNAUTHORIZED,
            "{path} must not require the inbound inference API key"
        );
    }
}

#[tokio::test]
async fn worker_outbound_auth_uses_worker_key_and_never_client_key() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;

    // Both keys configured: client authenticates with router key, worker sees worker key.
    let cfg = config(Some("router-secret"), Some("worker-secret"));
    let app = build_router(build_ctx(cfg, &worker.url));
    let res = app
        .oneshot(chat_request(Some("Bearer router-secret")))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    {
        let seen = worker.captured.lock().unwrap();
        assert_eq!(
            seen.headers.get("authorization").map(String::as_str),
            Some("Bearer worker-secret"),
            "worker key must replace the client credential"
        );
        assert_ne!(
            seen.headers.get("authorization").map(String::as_str),
            Some("Bearer router-secret")
        );
    }

    // Only worker key configured: it still wins over a client Authorization.
    let worker2 = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(None, Some("worker-secret"));
    let app = build_router(build_ctx(cfg, &worker2.url));
    let res = app
        .oneshot(chat_request(Some("Bearer client-key")))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        worker2
            .captured
            .lock()
            .unwrap()
            .headers
            .get("authorization")
            .map(String::as_str),
        Some("Bearer worker-secret")
    );

    // No keys configured: upstream passthrough behavior is unchanged.
    let worker3 = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config(None, None);
    let app = build_router(build_ctx(cfg, &worker3.url));
    let res = app
        .oneshot(chat_request(Some("Bearer client-key")))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        worker3
            .captured
            .lock()
            .unwrap()
            .headers
            .get("authorization")
            .map(String::as_str),
        Some("Bearer client-key")
    );
}

#[tokio::test]
async fn worker_management_auth_stays_separate_from_inbound_api_key() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let mut cfg = config(Some("router-secret"), None);
    cfg.server.worker_management_auth = Some("Bearer mgmt-secret".parse().unwrap());
    let app = build_router(build_ctx(cfg, &worker.url));

    let body = serde_json::to_vec(&serde_json::json!({
        "url": "http://127.0.0.1:9",
        "model_ids": ["tiny"],
        "mode": "plain"
    }))
    .unwrap();
    let req = |auth: Option<&str>| {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/workers")
            .header("content-type", "application/json");
        if let Some(auth) = auth {
            builder = builder.header(header::AUTHORIZATION, auth);
        }
        builder.body(Body::from(body.clone())).unwrap()
    };

    let res = app
        .clone()
        .oneshot(req(Some("Bearer router-secret")))
        .await
        .unwrap();
    assert_eq!(
        res.status(),
        StatusCode::UNAUTHORIZED,
        "inbound router key must not satisfy worker management auth"
    );
    let res = app.clone().oneshot(req(None)).await.unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    let res = app.oneshot(req(Some("Bearer mgmt-secret"))).await.unwrap();
    assert_ne!(
        res.status(),
        StatusCode::UNAUTHORIZED,
        "management key must pass the management auth check"
    );
}

#[tokio::test]
async fn api_key_is_redacted_from_debug_output() {
    let cfg = config(Some("router-secret"), None);
    let debug = format!("{cfg:?}");
    assert!(!debug.contains("router-secret"), "{debug}");
    assert!(debug.contains("ApiKey(<redacted>)"), "{debug}");
}
