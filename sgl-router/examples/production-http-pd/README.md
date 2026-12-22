# Production-shaped HTTP PD reference (non-production)

This directory is a **reference** for the first real-model joint test. It is not
deployed by CI and must not be applied to production unchanged.

It captures the production SMG-compatible shape:

- one router in front of one prefill and one decode EndpointSlice;
- EndpointSlice discovery by the labels actually published by the services
  (`app`, `role`), not the old SMG `component` / `rank` Pod selectors;
- HTTP PD with roles and bootstrap ports read from each worker's `/server_info`;
- production-shaped body limit and timeouts;
- worker-management and internal KV snapshot credentials;
- `/healthz` for liveness and `/readyz` for readiness.

## Replace before use

| Placeholder | Meaning |
|---|---|
| `__NAMESPACE__` | test namespace, e.g. `ske-model-test` |
| `__ROUTER_IMAGE__` | locally built/released sgl-router image |
| `__MODEL_ID__` | model id clients send, e.g. `glm53-flash` |
| `__MODEL_LABEL__` | value for the router Pod's `model` label |
| `__TOKENIZER_PATH__` | local `tokenizer.json` path or HF repo id |
| `__MODEL_HOST_PATH__` | host directory containing the model/tokenizer, present on the target node(s) |
| `__PREFILL_APP__` | prefill Service/Pod `app` label |
| `__DECODE_APP__` | decode master `app` label |
| `__ROUTER_API_KEY__` | inbound business API key (use a Secret) |
| `__MANAGEMENT_API_KEY__` | worker management / internal topology key (use a Secret) |
| `__OTLP_ENDPOINT__` | collector endpoint, or remove the two trace args |

Do not commit real key values. The placeholders are deliberately not backed by
a Secret in this reference so the file cannot be mistaken for a runnable
production manifest; inject them with the test environment's secret mechanism.

## Discovery contract

The production EndpointSlices in `ske-model` carry:

- prefill: `app=<group>-prefill`, `model=...`, `role=prefill`, port `http` 8080;
- decode master: `app=<group>-decode`, `model=...`, `role=decode`, port `http` 8080.

They do **not** carry the old SMG `component` or `rank` labels. The reference
therefore uses:

```text
--prefill-selector app=__PREFILL_APP__,role=prefill
--decode-selector  app=__DECODE_APP__,role=decode
```

The router reads `disaggregation_mode` and `disaggregation_bootstrap_port` from
each worker's `/server_info`; the production bootstrap annotation
`sglang.ai/bootstrap-port` is not required. The ServiceAccount needs
`endpointslices` `get/list/watch` in the namespace. A Service with a port named
`http` is enough for VM scraping; do not add a second Service port pointing at
the same 8000 listener unless the scraper is intentionally configured for it.

## Files

- `router.yaml` — ServiceAccount/Role/RoleBinding, Service, and Deployment.

Validate offline before applying:

```bash
python -c "import yaml; list(yaml.safe_load_all(open('router.yaml')))"
```

The sidecar adaptation is separate; see
`smg-tokenizer-investigation/23-router-platform-adaptation-handoff.md` in the
umbrella workspace. The unmodified `sglang-metrics-aggregator:v0.1.1` expects the
old SMG `/workers` object; it cannot parse the new router's native
`Vec<WorkerView>` and must be adapted by its owner.
