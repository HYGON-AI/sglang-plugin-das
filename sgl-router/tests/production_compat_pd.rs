// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Joint HTTP PD mock verification for F14/F15/F16:
//! 1 Router + 2 Mock Prefill workers + 1 Mock Decode worker + OTLP collector.

#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{hex, settle_open_spans, start_grpc_collector, string_attribute};
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Json;
use sgl_router::config::{
    ApiKey, Config, DiscoveryBackend, InflightLoadConfig, LogFormat, ModelConfig,
    ObservabilityConfig, OtlpProtocol, PolicyKind, ProxyConfig, ServerConfig,
    StaticUrlsDiscoveryConfig, TraceConfig, TraceLevel,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults as build_policy_registry;
use sgl_router::proxy::Proxy;
use sgl_router::server::app_context::AppContext;
use sgl_router::telemetry::Telemetry;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tower::ServiceExt;

const ROUTER_KEY: &str = "router-secret";
const WORKER_KEY: &str = "worker-secret";
const MANAGEMENT_KEY: &str = "management-secret";
const CALLER_TRACE_ID: &str = "0af7651916cd43dd8448eb211c80319c";
const CALLER_SPAN_ID: &str = "b7ad6b7169203331";
const CALLER_TRACE_ID_2: &str = "4bf92f3577b34da6a3ce929d0e0e4736";

#[derive(Clone, Debug)]
struct Recorded {
    headers: HashMap<String, String>,
    body: serde_json::Value,
}

#[derive(Clone)]
struct MockWorker {
    url: String,
    recorded: Arc<Mutex<Vec<Recorded>>>,
    aborts: Arc<Mutex<Vec<String>>>,
}

impl MockWorker {
    async fn start() -> Self {
        let recorded: Arc<Mutex<Vec<Recorded>>> = Arc::default();
        let aborts: Arc<Mutex<Vec<String>>> = Arc::default();
        let state = (recorded.clone(), aborts.clone());
        let app = axum::Router::new()
            .route("/v1/chat/completions", post(chat))
            .route("/abort_request", post(abort))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            url,
            recorded,
            aborts,
        }
    }

    fn clear(&self) {
        self.recorded.lock().unwrap().clear();
        self.aborts.lock().unwrap().clear();
    }

    fn requests(&self) -> Vec<Recorded> {
        self.recorded.lock().unwrap().clone()
    }
}

async fn chat(
    State((recorded, _aborts)): State<(Arc<Mutex<Vec<Recorded>>>, Arc<Mutex<Vec<String>>>)>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let mut seen = HashMap::new();
    for (name, value) in headers.iter() {
        if let Ok(value) = value.to_str() {
            seen.insert(name.as_str().to_owned(), value.to_owned());
        }
    }
    recorded.lock().unwrap().push(Recorded {
        headers: seen,
        body: body.clone(),
    });
    if body.get("stream").and_then(|v| v.as_bool()) == Some(true) {
        let chunk = |delta: serde_json::Value, finish: Option<&str>| {
            serde_json::json!({
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "tiny",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
            })
        };
        let events = [
            chunk(serde_json::json!({"content": "ok"}), None),
            chunk(serde_json::json!({}), Some("stop")),
        ]
        .map(|event| format!("data: {event}\n\n"));
        return (
            [(header::CONTENT_TYPE, "text/event-stream")],
            format!("{}data: [DONE]\n\n", events.join("")),
        )
            .into_response();
    }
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
    .into_response()
}

async fn abort(
    State((_recorded, aborts)): State<(Arc<Mutex<Vec<Recorded>>>, Arc<Mutex<Vec<String>>>)>,
    Json(body): Json<serde_json::Value>,
) -> StatusCode {
    if let Some(rid) = body.get("rid").and_then(|v| v.as_str()) {
        aborts.lock().unwrap().push(rid.to_owned());
    }
    StatusCode::OK
}

fn config() -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            api_key: Some(ApiKey::new(ROUTER_KEY.to_owned())),
            worker_auth: Some(format!("Bearer {WORKER_KEY}").parse().unwrap()),
            worker_management_auth: Some(format!("Bearer {MANAGEMENT_KEY}").parse().unwrap()),
            forward_request_headers: vec![
                "x-req-id".into(),
                "x-router-id".into(),
                "x-session-id".into(),
            ],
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

fn build_test_router(cfg: Config, workers: &[(WorkerMode, String, Option<u16>)]) -> axum::Router {
    let allowlist = sgl_router::server::header_utils::parse_forward_header_allowlist(
        &cfg.server.forward_request_headers,
    )
    .unwrap();
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    for (idx, (mode, url, bootstrap_port)) in workers.iter().enumerate() {
        registry
            .add(WorkerSpec {
                id: WorkerId(format!("w{idx}")),
                url: url.clone(),
                mode: *mode,
                model_ids: vec![ModelId("tiny".into())],
                bootstrap_port: *bootstrap_port,
                ..Default::default()
            })
            .unwrap();
    }
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let proxy = Arc::new(
        Proxy::new(Duration::from_secs(5))
            .unwrap()
            .with_worker_auth(cfg.server.worker_auth.clone())
            .with_inbound_api_key(cfg.server.api_key.is_some())
            .with_forward_request_headers(allowlist),
    );
    let ctx = Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies));
    sgl_router::server::app::build_router(ctx)
}

fn request(headers: &[(&str, &str)], stream: bool) -> Request<Body> {
    let body = serde_json::to_vec(&serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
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

async fn send(app: &axum::Router, headers: &[(&str, &str)], stream: bool) -> (StatusCode, String) {
    let res = app.clone().oneshot(request(headers, stream)).await.unwrap();
    let status = res.status();
    let body = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

async fn get_status(app: &axum::Router, path: &str, auth: Option<&str>) -> StatusCode {
    let mut builder = Request::builder().method("GET").uri(path);
    if let Some(auth) = auth {
        builder = builder.header(header::AUTHORIZATION, auth);
    }
    app.clone()
        .oneshot(builder.body(Body::empty()).unwrap())
        .await
        .unwrap()
        .status()
}

async fn wait_pd_requests(
    prefills: &[&MockWorker],
    decode: &MockWorker,
) -> (Vec<Recorded>, Vec<Recorded>) {
    for _ in 0..400 {
        let prefill_requests: Vec<Recorded> = prefills
            .iter()
            .flat_map(|worker| worker.requests())
            .collect();
        let decode_requests = decode.requests();
        if prefill_requests.len() == 1 && decode_requests.len() == 1 {
            return (prefill_requests, decode_requests);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("PD request did not reach one prefill and the decode worker");
}

fn traceparent_parts(value: &str) -> (String, String, String) {
    let fields: Vec<&str> = value.split('-').collect();
    assert_eq!(fields.len(), 4, "traceparent={value}");
    assert_eq!(fields[0], "00");
    (
        fields[1].to_owned(),
        fields[2].to_owned(),
        fields[3].to_owned(),
    )
}

#[tokio::test]
async fn production_compat_pd_mock_chain() {
    let (collector_url, collector) = start_grpc_collector().await;
    let telemetry = Telemetry::init(
        "warn",
        LogFormat::Text,
        &TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: Some(collector_url),
            trace_sampler_ratio: Some(1.0),
            trace_level: Some(TraceLevel::All),
            otlp_traces_protocol: Some(OtlpProtocol::Grpc),
        },
    )
    .unwrap();

    let p1 = MockWorker::start().await;
    let p2 = MockWorker::start().await;
    let decode = MockWorker::start().await;
    let app = build_test_router(
        config(),
        &[
            (WorkerMode::Prefill, p1.url.clone(), Some(8997)),
            (WorkerMode::Prefill, p2.url.clone(), Some(8998)),
            (WorkerMode::Decode, decode.url.clone(), None),
        ],
    );

    // Management and internal topology are independent of the inference key.
    assert_eq!(
        get_status(&app, "/workers", None).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        get_status(&app, "/workers", Some("Bearer router-secret")).await,
        StatusCode::UNAUTHORIZED,
        "the inbound business key must not unlock worker management"
    );
    assert_eq!(
        get_status(&app, "/workers", Some("Bearer management-secret")).await,
        StatusCode::SERVICE_UNAVAILABLE,
        "the test router has no worker control service, but the key passed auth"
    );
    assert_eq!(
        get_status(&app, "/internal/kv_snapshot", None).await,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        get_status(
            &app,
            "/internal/kv_snapshot",
            Some("Bearer management-secret")
        )
        .await,
        StatusCode::NOT_FOUND,
        "authorized snapshot access reaches the route; no local tree is present"
    );

    // 1) Non-streaming valid request through the full chain.
    let traceparent = format!("00-{CALLER_TRACE_ID}-{CALLER_SPAN_ID}-01");
    let headers = [
        ("authorization", "Bearer router-secret"),
        ("x-req-id", "req-pd-001"),
        ("x-router-id", "user-001"),
        ("x-session-id", "sess-001"),
        ("x-custom-header", "must-not-forward"),
        ("traceparent", traceparent.as_str()),
    ];
    let (status, body) = send(&app, &headers, false).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains("\"id\":\"chatcmpl-test\""), "{body}");
    let (prefill_requests, decode_requests) = wait_pd_requests(&[&p1, &p2], &decode).await;
    let p_req = &prefill_requests[0];
    let d_req = &decode_requests[0];
    assert_eq!(
        p_req.body.get("bootstrap_room"),
        d_req.body.get("bootstrap_room"),
        "prefill and decode must share the PD bootstrap room"
    );
    assert!(p_req.body.get("bootstrap_room").is_some());
    for (side, req) in [("prefill", p_req), ("decode", d_req)] {
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some("Bearer worker-secret"),
            "{side} must receive worker credential, not router key"
        );
        assert_eq!(
            req.headers.get("x-req-id").map(String::as_str),
            Some("req-pd-001"),
            "{side} x-req-id"
        );
        assert_eq!(
            req.headers.get("x-request-id").map(String::as_str),
            Some("req-pd-001"),
            "{side} mirrored x-request-id"
        );
        assert_eq!(
            req.headers.get("x-router-id").map(String::as_str),
            Some("user-001"),
            "{side} x-router-id"
        );
        assert_eq!(
            req.headers.get("x-session-id").map(String::as_str),
            Some("sess-001"),
            "{side} x-session-id"
        );
        assert!(
            !req.headers.contains_key("x-custom-header"),
            "{side} must not receive unlisted header"
        );
        assert!(
            !req.headers.values().any(|value| value.contains(ROUTER_KEY)),
            "{side} must never receive the inbound router key"
        );
        let tp = req
            .headers
            .get("traceparent")
            .expect("traceparent injected");
        let (trace_id, span_id, flags) = traceparent_parts(tp);
        assert_eq!(trace_id, CALLER_TRACE_ID, "{side} trace id");
        assert_ne!(
            span_id, CALLER_SPAN_ID,
            "{side} span id must be router span"
        );
        assert_eq!(flags, "01", "{side} sampled flag");
    }

    // 2) Streaming valid request with a different business id and trace.
    p1.clear();
    p2.clear();
    decode.clear();
    let traceparent_2 = format!("00-{CALLER_TRACE_ID_2}-{CALLER_SPAN_ID}-01");
    let stream_headers = [
        ("authorization", "Bearer router-secret"),
        ("x-req-id", "req-pd-stream-002"),
        ("x-session-id", "sess-002"),
        ("traceparent", traceparent_2.as_str()),
    ];
    let (status, body) = send(&app, &stream_headers, true).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    let (prefill_requests, decode_requests) = wait_pd_requests(&[&p1, &p2], &decode).await;
    for req in prefill_requests.iter().chain(decode_requests.iter()) {
        assert_eq!(
            req.headers.get("x-request-id").map(String::as_str),
            Some("req-pd-stream-002")
        );
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some("Bearer worker-secret")
        );
        let (trace_id, _, _) =
            traceparent_parts(req.headers.get("traceparent").expect("traceparent"));
        assert_eq!(trace_id, CALLER_TRACE_ID_2);
    }

    // 3) Invalid authentication and invalid request IDs never reach workers.
    p1.clear();
    p2.clear();
    decode.clear();
    let (status, body) = send(
        &app,
        &[
            ("x-req-id", "req-no-auth"),
            ("traceparent", traceparent.as_str()),
        ],
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    let (status, body) = send(
        &app,
        &[
            ("authorization", "Bearer wrong-router-key"),
            ("x-req-id", "req-wrong-auth"),
        ],
        false,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    let (status, body) = send(
        &app,
        &[
            ("authorization", "Bearer router-secret"),
            ("x-req-id", "bad id with spaces"),
        ],
        false,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("invalid_business_request_id"), "{body}");
    let (status, body) = send(
        &app,
        &[
            ("authorization", "Bearer router-secret"),
            ("x-req-id", "req-conflict-a"),
            ("x-req-id", "req-conflict-b"),
        ],
        false,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        p1.requests().is_empty(),
        "rejected requests must not reach prefill 1"
    );
    assert!(
        p2.requests().is_empty(),
        "rejected requests must not reach prefill 2"
    );
    assert!(
        decode.requests().is_empty(),
        "rejected requests must not reach decode"
    );

    // 4) Trace association: P/D traceparent span ids are exported router spans,
    // and the business id does not replace the trace id or OpenAI response id.
    settle_open_spans().await;
    telemetry.shutdown().await;
    let spans = collector.spans();
    let root = spans
        .iter()
        .find(|span| {
            span.name == "router.http"
                && hex(&span.trace_id) == CALLER_TRACE_ID
                && string_attribute(span, "url.path") == Some("/v1/chat/completions")
        })
        .expect("router root span in caller trace");
    assert_eq!(hex(&root.trace_id), CALLER_TRACE_ID);
    for (side, req) in [
        ("prefill", &prefill_requests[0]),
        ("decode", &decode_requests[0]),
    ] {
        let tp = req.headers.get("traceparent").unwrap();
        let (trace_id, span_id, _) = traceparent_parts(tp);
        assert_eq!(trace_id, CALLER_TRACE_ID_2, "{side}");
        assert!(
            spans
                .iter()
                .any(|span| hex(&span.trace_id) == trace_id && hex(&span.span_id) == span_id),
            "{side} traceparent span {span_id} must be an exported router span"
        );
    }
}
