import asyncio
import contextvars
import ipaddress
import json
import logging
import re
import weakref
from functools import lru_cache
from urllib.parse import urlsplit

from hcu_sglang.mem_cache.mooncake_client_metrics import (
    MAX_SNAPSHOT_BYTES,
    SNAPSHOT_PATH,
    MooncakeClientCollector,
    add_snapshot_route,
    receive_snapshot,
    start_client_metrics_reporter,
)

logger = logging.getLogger(__name__)
_grpc_args = contextvars.ContextVar("hcu_mooncake_grpc_args", default=None)
RANK_LABELS = ("dp_rank", "tp_rank", "pp_rank", "cp_rank")


def _server_args():
    from sglang.srt.runtime_context import get_server_args

    try:
        return get_server_args()
    except ValueError:
        return None


@lru_cache(maxsize=1)
def _collectors():
    from prometheus_client import Counter, Histogram

    return (
        Counter("sglang:waiting_queue_prefetch_scheduler_events_total", "Scheduler prefetch events",
                (*RANK_LABELS, "event")),
        Counter("sglang:waiting_queue_prefetch_events_total", "Mooncake prefetch events",
                (*RANK_LABELS, "event")),
        Histogram("sglang:waiting_queue_prefetch_duration_seconds", "Mooncake prefetch task duration",
                  (*RANK_LABELS, "result")),
        Histogram("sglang:waiting_queue_prefetch_ready_lead_seconds", "Ready-to-claim interval",
                  RANK_LABELS),
    )


@lru_cache(maxsize=1)
def _load_collectors():
    from prometheus_client import Counter, Histogram

    labels = (*RANK_LABELS, "source")
    return (
        Counter("sglang:l4_prefetched_tokens_total", "Restored external KV tokens", labels),
        Histogram("sglang:l4_prefetch_duration_seconds", "External KV load duration",
                  (*labels, "result")),
        Histogram("sglang:l4_prefetched_tokens_per_request", "Restored KV tokens per request",
                  labels, buckets=(16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)),
    )


class MooncakeLoadMetrics:
    def __init__(self, params):
        self.labels = {
            "dp_rank": getattr(params, "dp_rank", 0),
            "tp_rank": getattr(params, "tp_rank", 0),
            "pp_rank": params.pp_rank,
            "cp_rank": params.attn_cp_rank,
        }
        _collectors()

    def scheduler(self, event):
        _collectors()[0].labels(**self.labels, event=event).inc()

    def event(self, event):
        _collectors()[1].labels(**self.labels, event=event).inc()

    def result(self, status, duration):
        _collectors()[2].labels(**self.labels, result=status).observe(duration)

    def claim(self, lead):
        self.event("claimed")
        _collectors()[3].labels(**self.labels).observe(lead)

    def load(self, tokens, duration, success):
        token_total, elapsed, per_request = _load_collectors()
        labels = {**self.labels, "source": "mooncake"}
        elapsed.labels(**labels, result="success" if success else "failure").observe(duration)
        if success:
            token_total.labels(**labels).inc(tokens)
            per_request.labels(**labels).observe(tokens)


def _get_service_endpoint(args):
    from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

    multi_node = getattr(args, "nnodes", 1) > 1
    host = (
        NetworkAddress.parse(args.dist_init_addr).host
        if multi_node else (getattr(args, "host", None) or "0.0.0.0").strip("[]")
    )
    address = ipaddress.ip_address(NetworkAddress.resolve_host(host))
    if address.is_unspecified and not multi_node:
        address = ipaddress.ip_address(get_local_ip_auto())
    port = int(getattr(args, "port", None))
    if address.is_unspecified or not 1 <= port <= 65535:
        raise ValueError("Cannot resolve a concrete SGLang service IP:business-port")
    return NetworkAddress(str(address), port).to_host_port_str()


def after_warmup(result, store):
    args = _server_args()
    if args is None:
        return result
    try:
        endpoint = _get_service_endpoint(args)
    except (TypeError, ValueError) as error:
        logger.warning("Cannot identify SGLang service for Mooncake metrics: %s", error)
        return result
    native = store.store
    register = getattr(native, "set_service_endpoint", None)
    if callable(register):
        try:
            rc = register(endpoint)
            if rc:
                logger.warning(
                    "Failed to register Mooncake Master service metrics for %s (code %s); "
                    "continuing cache initialization. A shared client daemon retains its original "
                    "endpoint; use separate daemons per service for correct metric attribution.",
                    endpoint,
                    rc,
                )
        except Exception:
            logger.warning("Mooncake Master service metrics registration failed", exc_info=True)
    else:
        logger.warning("Mooncake Master service metrics require set_service_endpoint support")
    if (
        getattr(args, "enable_metrics", False)
        and not store.config.standalone_storage
        and getattr(store, "_hcu_client_metrics_finalizer", None) is None
    ):
        import torch

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        reporter = start_client_metrics_reporter(native, args, endpoint, rank)
        if reporter is not None:
            store._hcu_client_metrics_finalizer = weakref.finalize(store, reporter.close)
    return result


def before_close(store):
    finalize = getattr(store, "_hcu_client_metrics_finalizer", None)
    if finalize is not None:
        finalize()
        store._hcu_client_metrics_finalizer = None


def around_http_metrics(original, app):
    from prometheus_client import CollectorRegistry, make_asgi_app, multiprocess
    from starlette.routing import Mount

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    registry.register(MooncakeClientCollector())
    add_snapshot_route(app)
    route = Mount("/metrics", make_asgi_app(registry=registry))
    route.path_regex = re.compile("^/metrics(?P<path>.*)$")
    app.routes.append(route)


def around_log_filter(original, access_filter, record):
    path = getattr(record, "path", None)
    status = getattr(record, "status_code", None)
    if isinstance(record.args, tuple) and len(record.args) == 5:
        _, _, path, _, status = record.args
    request_line = getattr(record, "request_line", None)
    if isinstance(request_line, str):
        parts = request_line.split()
        if len(parts) >= 2:
            path = parts[1]
    if str(status) == "204" and isinstance(path, str):
        if path.startswith(("http://", "https://")):
            try:
                path = urlsplit(path).path
            except ValueError:
                return original(access_filter, record)
        if path.split("?", 1)[0] == SNAPSHOT_PATH:
            return False
    return original(access_filter, record)


def after_log_config(result, uvicorn_logging_config, server_args=None):
    name = "sglang_uvicorn_access_path_filter"
    uvicorn_logging_config.setdefault("filters", {}).setdefault(
        name, {"()": "sglang.srt.utils.common.UvicornAccessLogFilter"}
    )
    for group, target in (("handlers", "access"), ("loggers", "uvicorn.access")):
        options = uvicorn_logging_config.get(group, {}).get(target)
        if options is not None and name not in options.setdefault("filters", []):
            options["filters"].append(name)
    return result


async def around_serve_grpc(original, server_args, *args, **kwargs):
    token = _grpc_args.set(server_args)
    try:
        return await original(server_args, *args, **kwargs)
    finally:
        _grpc_args.reset(token)


def around_grpc_metrics(original, app):
    from aiohttp import web
    from prometheus_client import CollectorRegistry, multiprocess
    from prometheus_client.openmetrics.exposition import CONTENT_TYPE_LATEST, generate_latest
    from sglang.srt.utils.auth import AuthLevel, decide_request_auth

    args = _grpc_args.get()
    if args is None:
        return original(app)

    async def metrics_handler(request):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        registry.register(MooncakeClientCollector())
        return web.Response(body=generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    async def snapshot_handler(request):
        decision = decide_request_auth(
            method=request.method, path=SNAPSHOT_PATH,
            authorization_header=request.headers.get("Authorization"),
            api_key=getattr(args, "api_key", None),
            admin_api_key=getattr(args, "admin_api_key", None),
            auth_level=AuthLevel.NORMAL,
        )
        if not decision.allowed:
            return web.Response(status=decision.error_status_code)
        if request.method in ("GET", "HEAD"):
            return web.Response(status=204)
        body = bytearray()
        async for chunk in request.content.iter_chunked(65536):
            body.extend(chunk)
            if len(body) > MAX_SNAPSHOT_BYTES:
                return web.Response(status=413)
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("Expected a snapshot object")
            await asyncio.to_thread(receive_snapshot, payload)
        except (ValueError, TypeError):
            return web.Response(status=400)
        return web.Response(status=204)

    app.router.add_get("/metrics", metrics_handler)
    app.router.add_get(SNAPSHOT_PATH, snapshot_handler)
    app.router.add_post(SNAPSHOT_PATH, snapshot_handler)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    common = "sglang.srt.utils.common"
    grpc = "sglang.srt.entrypoints.grpc_server"
    store = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore"
    for target, hook, kind in (
        (common + ".add_prometheus_middleware", around_http_metrics, HookType.AROUND),
        (common + ".UvicornAccessLogFilter.filter", around_log_filter, HookType.AROUND),
        (common + "._configure_uvicorn_access_log_filter", after_log_config, HookType.AFTER),
        (grpc + ".serve_grpc", around_serve_grpc, HookType.AROUND),
        (grpc + "._add_metrics_routes", around_grpc_metrics, HookType.AROUND),
        (store + ".warmup", after_warmup, HookType.AFTER),
        (store + ".close", before_close, HookType.BEFORE),
    ):
        HookRegistry.register(target, hook, kind)
