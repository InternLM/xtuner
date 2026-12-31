import asyncio
import json
import time
from bisect import bisect_right
from collections import OrderedDict
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import cached_property, partial
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal, Optional

import numpy as np
import ray
from aiohttp import (
    ClientConnectionResetError,
    ClientConnectorError,
    ClientSession,
    ClientTimeout,
    ConnectionTimeoutError,
    TraceConfig,
    web,
)
from jinja2 import TemplateError

from transformers import AutoTokenizer
from xtuner.v1.rl.observability import Observation, observe_phase, otel
from xtuner.v1.rl.observability.model import ModelRequest, current_model_request
from xtuner.v1.rl.trace import close_trace, current_trace_runtime
from xtuner.v1.utils import get_logger

from ..tool_protocol import TurnProtocolAudit
from .cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from .message_matcher import MessageMatcher
from .multimodal import (
    collect_image_data,
    image_token_spans,
    image_trace_metadata,
)
from .protocol_adapter import (
    FMT_ANTHROPIC,
    FMT_OPENAI,  # noqa: F401
    SESSION_SERVER_ONLY_KEYS,
    AssistantTurnArtifact,
    BadRequestError,
    UpstreamResponseError,
    anthropic_request_to_openai,
    bool_request_value,
    build_data_cleaner,
    build_passthrough_request,
    build_worker_request,
    count_anthropic_image_blocks,
    detect_format,
    error_payload,
    extract_assistant_turn,
    extract_turn_finish_reason,
    filter_anthropic_user_tools,
    is_error_payload,
    is_generation_endpoint,
    is_lmdeploy_pre_generation_rejection,
    is_multimodal_request,
    maybe_json_loads,
    parse_anthropic_stream,
    parse_stream_response,
    request_uses_trace_store,
    resolve_render_options,
)
from .protocol_enforcer import ProtocolEnforcementMode, ToolProtocolEnforcer, ToolProtocolFamily
from .request_gate import (
    FORWARD_TIMEOUT,
    PendingBackendError,
    RequestGate,
    RequestLease,
    SessionRetiredError,
    SettlementReceipt,
)
from .session_forest import PrefixMatch, TurnNode, unpack_token_ids
from .session_routing import (
    DEFAULT_SESSION_HTTP_MAX_BODY_BYTES,
    bind_session_id,
    enable_request_tcp_keepalive,
    split_session_path,
    validate_client_max_size,
)
from .trace_store import get_store
from .turn_codec import TurnCodec, resolve_stop_words
from .utils import fetch_lmdeploy_routes, routed_expert_row_count


_HOP_BY_HOP_HEADERS = frozenset({"transfer-encoding", "content-length", "content-encoding"})


def _filter_response_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS}


def _strip_session_only_keys(body: dict[str, Any]) -> dict[str, Any]:
    if not SESSION_SERVER_ONLY_KEYS.intersection(body):
        return body
    return {k: v for k, v in body.items() if k not in SESSION_SERVER_ONLY_KEYS}


@dataclass(frozen=True, slots=True)
class _TraceRequest:
    """请求解析后的不可变规范化视图（on_request 与 fallback 共用，支持直接整对象比对）。"""

    messages: tuple[dict[str, Any], ...]
    tools: Any
    template_args: dict[str, Any]
    images: tuple[str, ...]
    media_keys: tuple[str, ...]
    is_multimodal: bool


@dataclass(frozen=True, slots=True)
class PreparedTurn:
    """on_request -> on_response 冻结句柄，内嵌 _TraceRequest 消除重复平铺。"""

    session_id: str
    request: _TraceRequest
    parent_seq: int | None = None
    matched_message_count: int = 0
    matched_media_count: int = 0
    prefix_token_count: int = 0
    prefix_routed: bool = False
    prefix_expert_layout: tuple[int, int, str] | None = None
    prefix_multimodal_eligible: bool = False
    prefix_token_ids: tuple[int, ...] = ()
    delta_text: str = ""
    delta_token_ids: tuple[int, ...] = ()
    session_has_nodes: bool = False
    mismatch_reason: str | None = None

    @classmethod
    def from_match(
        cls,
        session_id: str,
        request: _TraceRequest,
        match: PrefixMatch | None,
        *,
        prefix_ids: tuple[int, ...] = (),
        delta_text: str = "",
        delta_token_ids: tuple[int, ...] = (),
        session_has_nodes: bool = False,
        mismatch_reason: str | None = None,
    ) -> "PreparedTurn":
        """根据 PrefixMatch 统一构造 PreparedTurn，收敛文本/多模态/本地兜底的字段拼装。"""
        if match is None or match.parent_seq is None:
            return cls(
                session_id=session_id,
                request=request,
                delta_text=delta_text,
                delta_token_ids=delta_token_ids,
                session_has_nodes=session_has_nodes,
                mismatch_reason=mismatch_reason,
            )
        return cls(
            session_id=session_id,
            request=request,
            parent_seq=match.parent_seq,
            matched_message_count=match.matched_message_count,
            matched_media_count=match.matched_media_count,
            prefix_token_count=match.token_count,
            prefix_routed=match.routed,
            prefix_expert_layout=match.expert_layout,
            prefix_multimodal_eligible=match.multimodal_prefix_eligible,
            prefix_token_ids=prefix_ids,
            delta_text=delta_text,
            delta_token_ids=delta_token_ids,
            session_has_nodes=session_has_nodes,
            mismatch_reason=mismatch_reason,
        )

    @property
    def messages(self) -> tuple[dict[str, Any], ...]:
        return self.request.messages

    @property
    def tools(self) -> Any:
        return self.request.tools

    @property
    def template_args(self) -> dict[str, Any]:
        return self.request.template_args

    @property
    def images(self) -> tuple[str, ...]:
        return self.request.images

    @property
    def media_keys(self) -> tuple[str, ...]:
        return self.request.media_keys

    @property
    def is_multimodal(self) -> bool:
        return self.request.is_multimodal


@dataclass(frozen=True, slots=True)
class _ForwardPlan:
    """Stage 1-2 产出的不可变转发计划，消除跨阶段共享可变局部变量。"""

    path: str
    fmt: str
    target_url: str
    headers: dict[str, str]
    body_bytes: bytes
    is_gen_endpoint: bool
    is_stream: bool
    trace_active: bool
    orig_req_body: dict[str, Any] | None
    worker_req: dict[str, Any] | None
    prepared: PreparedTurn | None
    is_multimodal: bool | None
    clean_data: Callable[[dict[str, Any]], bool] | None
    prepare_s: float


@dataclass(slots=True)
class _UpstreamResult:
    """Stage 3 上游转发输出（流式或缓冲非流式）。"""

    status: int
    is_success: bool
    headers: dict[str, str]
    raw_body: bytes
    parsed_json: Any = None
    parse_error: Exception | None = None
    stream_response: web.StreamResponse | None = None
    client_alive: bool = True
    forward_s: float = 0.0


@dataclass(frozen=True, slots=True)
class _TraceOutcome:
    """Stage 4 响应解析与落盘结果（含 D1-A commit_turn 真实写入标志）。"""

    response_data: dict[str, Any] | None
    committed: bool
    session_error_msg: str | None
    skip_done: bool
    trace_s: float
    protocol_audit: TurnProtocolAudit | None = None


@dataclass(frozen=True, slots=True)
class _SettlementSummary:
    """Stage 5 租约结算摘要。"""

    inject_request_id: bool
    terminal: str
    backend_ended: bool
    trace_committed: bool


@dataclass(frozen=True, slots=True)
class _DecodedRoutes:
    """纯文本与多模态共用的 R3 路由解码与切片结果。"""

    routes: np.ndarray | None
    route_base: int
    expert_layout: tuple[int, int, str] | None

    def slice_for_commit(self, route_base: int | None = None) -> np.ndarray | None:
        if self.routes is None:
            return None
        base = self.route_base if route_base is None else route_base
        return self.routes[base:]


@dataclass(frozen=True, slots=True)
class _MultimodalAttachment:
    """多模态提交阶段的父前缀挂接决策。"""

    parent_seq: int | None
    matched_len: int
    matched_messages: int
    matched_images: int


class SessionServer:
    """SessionServer intercepts and records requests sent to a remote LLM API
    worker.

    It acts as a reverse-proxy in front of an already running worker (lmdeploy,
    sglang, vllm). Each supported endpoint is transparently forwarded along
    its native path with its native response shape — only the on_request and
    on_response hooks normalize messages to OpenAI form so the tokenizer +
    ``trace_store`` always see one shape.

    Supported endpoints:

    - ``POST /v1/chat/completions`` — passthrough
    - ``POST /v1/messages`` (Anthropic) — passthrough; hooks render the
      request via the lmdeploy adapter to drive prefix-cache lookup, swap
      ``messages``/``system`` out for raw
      ``input_ids`` on the wire (lmdeploy requires this when ``input_ids`` is
      set), then re-assemble the OpenAI-shaped trace from the anthropic
      response.

    The ``/v1/responses`` endpoint is intentionally rejected (501) because the
    upstream worker does not implement it.

    Args:
        worker_base_url (str): The base URL of the real worker (e.g. "http://127.0.0.1:8000")
        tokenizer_path (str): The path to the tokenizer model.
        host (str): Host for this session server to listen on.
        port (int): Port for this session server to listen on.
        request_timeout (float): Total timeout in seconds for forwarding requests to the worker.
        read_bufsize (int): Buffer limit for line reader in ClientSession. Default is 64MB (2**26).
        client_max_size (int): Maximum incoming request body size in bytes. Defaults to 16 MiB.
        enable_return_routed_experts (bool): Whether the worker collects routing data.
        supports_routed_experts_start_len (bool): Whether the worker accepts routing offsets.
        trace_store_matcher (MessageMatcher | Literal["strict", "claude_code"] | None): Explicit matcher
            used to verify or initialize the shared RolloutTraceStore singleton.
        tool_protocol_enforcement (ProtocolEnforcementMode): Online tool-call protocol enforcement mode
            ("off", "audit", or "enforce").
        tool_protocol_family (ToolProtocolFamily): Tool-call protocol family audited online ("none", "glm",
            or "qwen3_5").
    """

    enable_return_routed_experts: bool = False
    supports_routed_experts_start_len: bool = False
    multimodal_trace_image_token_id: int | None = None
    request_gate: RequestGate | None = None
    defer_forward_timeouts: bool = False
    observation_dir: str | None = None
    run_id: str | None = None
    stop_word: str = ""
    stop_words: tuple[str, ...] = ()
    tool_protocol_enforcement: ProtocolEnforcementMode = "off"
    tool_protocol_family: ToolProtocolFamily = "none"
    _lmdeploy_actor: Optional[ray.actor.ActorHandle] = None

    def __init__(
        self,
        worker_base_url: str,
        tokenizer_path: str,
        host: str = "127.0.0.1",
        port: int = 8080,
        request_timeout: float = 1200.0,
        read_bufsize: int = 2**26,
        enable_return_routed_experts: bool = False,
        supports_routed_experts_start_len: bool = False,
        cross_weight_update_rollout: CrossWeightUpdateRolloutConfig | None = None,
        defer_forward_timeouts: bool = False,
        observation_dir: str | None = None,
        run_id: str | None = None,
        *,
        client_max_size: int = DEFAULT_SESSION_HTTP_MAX_BODY_BYTES,
        multimodal_trace_image_token_id: int | None = None,
        trace_store_matcher: MessageMatcher | Literal["strict", "claude_code"] | None = None,
        tool_protocol_enforcement: ProtocolEnforcementMode = "off",
        tool_protocol_family: ToolProtocolFamily = "none",
    ):
        self.client_max_size = validate_client_max_size(client_max_size)
        if multimodal_trace_image_token_id is not None and (
            type(multimodal_trace_image_token_id) is not int or multimodal_trace_image_token_id < 0
        ):
            raise ValueError("multimodal_trace_image_token_id must be a non-negative int")
        self.multimodal_trace_image_token_id = multimodal_trace_image_token_id
        self.worker_base_url = worker_base_url.rstrip("/")
        self.observation_dir = observation_dir
        self.run_id = run_id
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.tool_protocol_enforcement = tool_protocol_enforcement
        self.tool_protocol_family = tool_protocol_family
        # 构造期预构建并校验协议执行器枚举，使非法 mode/family 在连接 Ray TraceStore 前立即暴露。
        _ = self._protocol_enforcer
        self.host = host
        self.port = port
        self.request_timeout = request_timeout
        self.read_bufsize = read_bufsize
        self.enable_return_routed_experts = enable_return_routed_experts
        self.supports_routed_experts_start_len = supports_routed_experts_start_len
        self.defer_forward_timeouts = defer_forward_timeouts
        # Cross-weight-update rollout servers are born closed: no request may observe version zero before the first publish.
        self.request_gate = (
            RequestGate(wait_timeout=cross_weight_update_rollout.wait_timeout, initially_open=False)
            if cross_weight_update_rollout is not None
            else None
        )
        self.store = get_store(matcher=trace_store_matcher)
        if trace_store_matcher is not None:
            get_logger().info(f"SessionServer connected to RolloutTraceStore (matcher={trace_store_matcher!r})")
        self.stop_word = self.tokenizer.eos_token or ""
        self.stop_words = resolve_stop_words(tokenizer_path, self.tokenizer)

        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._lmdeploy_actor: Optional[ray.actor.ActorHandle] = None
        # 仅服务无 request_state 的直接单测 on_request->on_response 本地兜底；生产路径只走 request_state["prepared"]。
        self._pending_prepared: OrderedDict[str, PreparedTurn] = OrderedDict()
        # F3: 构造期预热 2 元组 (key, codec) 缓存，避免首轮并发重复构造 TurnCodec。
        _ = self._turn_codec

    @property
    def url(self) -> str:
        """The bound URL for the SessionServer."""
        return f"http://{self.host}:{self.port}"

    async def start(self):
        """Start the SessionServer proxy application."""
        if self._site is not None:
            return

        self._app = web.Application(client_max_size=self.client_max_size)
        self._app.router.add_route("*", "/{path:.*}", self._handle_request)

        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        get_logger().info(f"SessionServer listening on {self.url} (Forwarding to {self.worker_base_url})")

    async def stop(self):
        """Cleanly stop the SessionServer application."""
        if self._runner:
            await self._runner.cleanup()
        self._site = None
        self._runner = None
        self._app = None
        get_logger().info("SessionServer stopped.")

    @property
    def _active_stop_words(self) -> tuple[str, ...]:
        return self.stop_words or ((self.stop_word,) if self.stop_word else ())

    @property
    def _turn_codec(self) -> TurnCodec:
        """按 tokenizer/停机符/图像占位键惰性缓存 TurnCodec，兼容 __new__ 直设字段的单测。"""
        key = (
            id(self.tokenizer),
            self._active_stop_words,
            self.multimodal_trace_image_token_id,
        )
        cached = self.__dict__.get("_turn_codec_cache")
        if cached is not None and cached[0] == key:
            return cached[1]
        codec = TurnCodec(
            self.tokenizer,
            stop_words=self._active_stop_words,
            multimodal_trace_image_token_id=self.multimodal_trace_image_token_id,
        )
        self.__dict__["_turn_codec_cache"] = (key, codec)
        return codec

    @property
    def _protocol_enforcer(self) -> ToolProtocolEnforcer:
        """按模式、协议族与 tokenizer 惰性缓存 ToolProtocolEnforcer，兼容 __new__ 单测。"""
        tokenizer = getattr(self, "tokenizer", None)
        key = (self.tool_protocol_enforcement, self.tool_protocol_family, id(tokenizer))
        cached = self.__dict__.get("_protocol_enforcer_cache")
        if cached is not None and cached[0] == key:
            return cached[1]
        enforcer = ToolProtocolEnforcer(
            mode=self.tool_protocol_enforcement,
            family=self.tool_protocol_family,
            tokenizer=tokenizer,
        )
        self.__dict__["_protocol_enforcer_cache"] = (key, enforcer)
        return enforcer

    @cached_property
    def _merge_anthropic_system(self) -> bool:
        from lmdeploy.serve.anthropic.adapter import detect_inline_system_support

        # Match LMDeploy's native route before replacing messages with raw
        # tokens. Qwen needs one leading system turn; inline-capable templates
        # retain message order. Probe once, only when Anthropic is used.
        template = SimpleNamespace(
            messages2prompt=partial(self.tokenizer.apply_chat_template, tokenize=False, add_generation_prompt=True)
        )
        return not detect_inline_system_support(template)

    @property
    def _reorders_parallel_tool_results(self) -> bool:
        """委托 TurnCodec 探针：模板是否按前置 tool_calls 重排连续 tool 结果。"""
        return self._turn_codec.reorders_parallel_tool_results

    def _get_pending_prepared(self) -> OrderedDict[str, PreparedTurn]:
        """实例级惰性获取本地兜底缓存，确保 SessionServer.__new__ 单测间绝不串状态。"""
        pending = self.__dict__.get("_pending_prepared")
        if pending is None:
            pending = OrderedDict()
            self.__dict__["_pending_prepared"] = pending
        return pending

    # -------------------------------------------------------------------------
    # Layer 1: HTTP 入口与门控准入
    # -------------------------------------------------------------------------

    async def _handle_request(self, request: web.Request) -> web.Response:
        """Admit generation requests behind the gate; forward everything else
        directly."""
        enable_request_tcp_keepalive(request)
        bound_body: dict[str, object] | None = None
        try:
            path_session, path = split_session_path(request.path)
            path = path.lstrip("/")
            if path_session is not None and request.method == "POST":
                bound_body = bind_session_id(await request.json(), path_session)
        except (ValueError, UnicodeDecodeError) as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=400)

        if self.request_gate is None or not is_generation_endpoint(request.method, path):
            return await self._forward_request(request, path=path, bound_body=bound_body)
        return await self._admit_and_forward_gated(request, path=path, bound_body=bound_body)

    async def _admit_and_forward_gated(
        self, request: web.Request, *, path: str, bound_body: dict[str, object] | None
    ) -> web.Response:
        assert self.request_gate is not None
        fmt = detect_format(path)
        try:
            body = bound_body if bound_body is not None else await request.json()
        except (ValueError, UnicodeDecodeError):
            return web.json_response(error_payload(fmt, "Invalid generation JSON", 400), status=400)
        # TODO(stream-support): Stream mode is currently rejected, but a streamed response can still be a complete
        # turn when it ends normally. Support stream mode end-to-end while still recording a complete-turn settlement
        # (backend ended + trace committed) before releasing the lease. (Review on PR #2297.)
        if not isinstance(body, dict) or body.get("stream") or not request_uses_trace_store(body):
            return web.json_response(
                error_payload(fmt, "cross-weight-update rollout requires nonstream traced generation", 400),
                status=400,
            )
        tracing = otel.enabled()
        observation = (
            Observation(
                Path(self.observation_dir) if self.observation_dir else None,
                {"run_id": self.run_id or body.get("model", ""), "session_id": str(body["session_id"])},
                "model",
            )
            if self.observation_dir or tracing
            else None
        )
        parent_carrier = otel.filter_carrier(request.headers) if tracing else None
        try:
            with (
                observation.activate(parent_carrier=parent_carrier) if observation else nullcontext(),
                ModelRequest(observation) if observation else nullcontext() as metrics,
            ):
                async with self.request_gate.request(str(body["session_id"])) as lease:
                    if metrics is not None:
                        metrics.admitted(lease.request_id, lease.model_step)
                    response = await self._forward_request(request, path=path, bound_body=body, lease=lease)
                    if metrics is not None:
                        metrics.data["http_status"] = response.status
                    return response
        except SessionRetiredError:
            return web.json_response(error_payload(fmt, "Agent session is retired", 410), status=410)
        except PendingBackendError as exc:
            return web.json_response(error_payload(fmt, str(exc), 409), status=409)

    # -------------------------------------------------------------------------
    # Layer 2: 6 阶段线性转发协调器
    # -------------------------------------------------------------------------

    async def _forward_request(
        self,
        request: web.Request,
        *,
        path: str,
        bound_body: dict[str, object] | None,
        lease: RequestLease | None = None,
    ) -> web.Response:
        """Proxy handler: prepare -> guard -> forward -> trace -> settle -> emit."""
        request_start = time.perf_counter()
        fmt = detect_format(path)
        # Reject /v1/responses outright — upstream worker doesn't implement it.
        if path.endswith("/responses") or "/v1/responses" in path:
            return web.json_response(
                error_payload(
                    fmt,
                    "/v1/responses is not supported by SessionServer (upstream worker has no responses endpoint).",
                    status=HTTPStatus.NOT_IMPLEMENTED,
                    error_type="not_implemented",
                ),
                status=HTTPStatus.NOT_IMPLEMENTED,
            )

        # Stage 1-2: 解析请求并执行 on_request (RPC #1) 或非生成端点剥离
        plan_or_err = await self._prepare_forward_plan(request, path=path, fmt=fmt, bound_body=bound_body, lease=lease)
        if isinstance(plan_or_err, web.Response):
            return plan_or_err
        plan = plan_or_err

        # on_request() 等待前缀缓存期间训练侧可能已永久关闭门控，禁止在关门后再启动后端生成。
        if lease is not None and self.request_gate is not None and self.request_gate.is_closed:
            lease.settlement = SettlementReceipt(backend_ended=True, outcome="not_started_gate_closed")
            return web.json_response(error_payload(fmt, "Agent session is retired", 410), status=410)

        # Stage 3: 上游转发（流式 / 非流式分路）
        upstream = await self._execute_upstream_forward(request, plan, lease=lease)

        # Stage 4: 响应解析与 on_response 落盘 (RPC #2)
        trace_outcome = await self._run_response_trace_pipeline(plan, upstream, lease=lease)

        # Stage 5: 租约结算与观测记录
        settlement = self._settle_request_lease(lease, plan, upstream, trace_outcome)

        # Stage 6: 清洗并写出客户端 HTTP 响应
        return await self._emit_client_response(
            plan, upstream, trace_outcome, settlement, lease=lease, request_start=request_start
        )

    # --- Stage 1-2 助手 ---

    async def _prepare_forward_plan(
        self,
        request: web.Request,
        *,
        path: str,
        fmt: str,
        bound_body: dict[str, object] | None,
        lease: RequestLease | None,
    ) -> _ForwardPlan | web.Response:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
        if fmt == FMT_ANTHROPIC:
            headers["anthropic-version"] = "2023-06-01"
        target_url = f"{self.worker_base_url}/{path}" + (f"?{request.query_string}" if request.query_string else "")
        if not is_generation_endpoint(request.method, path):
            return await self._prepare_non_generation_plan(request, path, fmt, target_url, headers, bound_body)
        return await self._prepare_generation_plan(request, path, fmt, target_url, headers, bound_body, lease)

    async def _prepare_non_generation_plan(
        self,
        request: web.Request,
        path: str,
        fmt: str,
        target_url: str,
        headers: dict[str, str],
        bound_body: dict[str, object] | None,
    ) -> _ForwardPlan:
        request_data: dict[str, Any] | None = None
        if bound_body is not None:
            request_data = _strip_session_only_keys(dict(bound_body))
            request_body = json.dumps(request_data).encode("utf-8")
        else:
            request_body = await request.read()
            # Only inspect object-shaped JSON. Lists, scalars and malformed bodies stay byte-for-byte untouched.
            if request_body and request_body.lstrip().startswith(b"{"):
                try:
                    parsed = json.loads(request_body)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    parsed = None
                if isinstance(parsed, dict):
                    request_data = _strip_session_only_keys(parsed)
                    if request_data is not parsed:
                        request_body = json.dumps(request_data).encode("utf-8")
        return _ForwardPlan(
            path=path,
            fmt=fmt,
            target_url=target_url,
            headers=headers,
            body_bytes=request_body,
            is_gen_endpoint=False,
            is_stream=bool(request_data.get("stream", False)) if request_data else False,
            trace_active=False,
            orig_req_body=None,
            worker_req=request_data,
            prepared=None,
            is_multimodal=None,
            clean_data=None,
            prepare_s=0.0,
        )

    async def _prepare_generation_plan(
        self,
        request: web.Request,
        path: str,
        fmt: str,
        target_url: str,
        headers: dict[str, str],
        bound_body: dict[str, object] | None,
        lease: RequestLease | None,
    ) -> _ForwardPlan | web.Response:
        request_body = b"" if bound_body is not None else await request.read()
        orig_req_body: dict[str, Any] | None = None
        worker_req: dict[str, Any] | None = None
        trace_enabled = False
        request_state: dict[str, Any] = {}
        prepare_s = 0.0
        orig_return_logprob = orig_return_token_ids = False
        orig_return_routed_experts = True

        if bound_body is not None or request_body:
            try:
                parsed = bound_body if bound_body is not None else json.loads(request_body)
                if isinstance(parsed, dict):
                    # Drop Anthropic server-side built-in tools lacking input_schema before any downstream step.
                    if fmt == FMT_ANTHROPIC and "tools" in parsed:
                        filtered = filter_anthropic_user_tools(parsed["tools"])
                        if filtered:
                            parsed["tools"] = filtered
                        else:
                            parsed.pop("tools", None)
                    orig_req_body = parsed
                    trace_enabled = request_uses_trace_store(parsed)
                    is_stream_req = bool_request_value(parsed.get("stream"), False)
                    if trace_enabled:
                        self._protocol_enforcer.validate_request(is_stream=is_stream_req)
                    orig_return_logprob = bool_request_value(
                        parsed.get("return_logprob", parsed.get("logprobs")), False
                    )
                    orig_return_token_ids = bool_request_value(parsed.get("return_token_ids"), False)
                    orig_return_routed_experts = bool_request_value(parsed.get("return_routed_experts"), True)

                    prepare_start = time.perf_counter()
                    worker_req = await self.on_request(
                        parsed, fmt, trace_enabled=trace_enabled, request_state=request_state
                    )
                    prepare_s = time.perf_counter() - prepare_start
                    request_body = json.dumps(worker_req).encode("utf-8")
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
            except BadRequestError as exc:
                message = f"SessionServer invalid request: {exc}"
                get_logger().warning(message)
                if lease is not None:
                    lease.settlement = SettlementReceipt(backend_ended=True, outcome="not_started")
                return web.json_response(
                    error_payload(fmt, message, status=HTTPStatus.BAD_REQUEST, error_type="invalid_request_error"),
                    status=HTTPStatus.BAD_REQUEST,
                )
            except SessionRetiredError:
                # 已退役/废弃会话在 prepare_turn 读路径即被拦截，统一返回 410。
                if lease is not None:
                    lease.settlement = SettlementReceipt(backend_ended=True, outcome="not_started_session_retired")
                return web.json_response(error_payload(fmt, "Agent session is retired", 410), status=410)
            except Exception as exc:
                message = f"SessionServer request hook failed: {type(exc).__name__}: {exc}"
                get_logger().error(message)
                if lease is not None:
                    # 准备阶段尚未发送请求头，确认后端未启动。
                    lease.settlement = SettlementReceipt(backend_ended=True, outcome="not_started")
                return web.json_response(error_payload(fmt, message), status=500)

        clean_data = (
            self._build_data_cleaner(
                fmt,
                orig_return_logprob=orig_return_logprob,
                orig_return_token_ids=orig_return_token_ids,
                orig_return_routed_experts=orig_return_routed_experts,
            )
            if worker_req is not None
            else None
        )
        return _ForwardPlan(
            path=path,
            fmt=fmt,
            target_url=target_url,
            headers=headers,
            body_bytes=request_body,
            is_gen_endpoint=True,
            is_stream=bool(worker_req.get("stream", False)) if worker_req else False,
            trace_active=trace_enabled,
            orig_req_body=orig_req_body,
            worker_req=worker_req,
            prepared=request_state.get("prepared"),
            is_multimodal=request_state.get("is_multimodal"),
            clean_data=clean_data,
            prepare_s=prepare_s,
        )

    # --- Stage 3 助手 ---

    async def _execute_upstream_forward(
        self, request: web.Request, plan: _ForwardPlan, *, lease: RequestLease | None
    ) -> _UpstreamResult:
        forward_start = time.perf_counter()
        # Only non-stream generation takes a lease, so this timeout scope owns
        # upstream I/O and excludes downstream streaming and trace hooks.
        async with self._forwarding_client(lease if not plan.is_stream else None, fmt=plan.fmt) as client:
            async with client.request(
                method=request.method,
                url=plan.target_url,
                headers=plan.headers,
                data=plan.body_bytes,
                allow_redirects=lease is None,
            ) as resp:
                if plan.is_stream:
                    result = await self._forward_stream_upstream(request, resp, plan)
                else:
                    result = await self._forward_non_stream_upstream(resp, plan)
        result.forward_s = time.perf_counter() - forward_start
        return result

    @asynccontextmanager
    async def _forwarding_client(self, lease: RequestLease | None, *, fmt: str):
        timeout = ClientTimeout(total=self.request_timeout, sock_connect=30)
        headers_sent = False
        trace_configs = []
        if lease is not None:

            async def mark_headers_sent(*_):
                nonlocal headers_sent
                headers_sent = True

            trace = TraceConfig()
            trace.on_request_headers_sent.append(mark_headers_sent)
            trace_configs.append(trace)

        try:
            async with ClientSession(
                read_bufsize=self.read_bufsize, timeout=timeout, trace_configs=trace_configs
            ) as client:
                yield client
        except ClientConnectorError as exc:
            if lease is None or headers_sent:
                raise
            # 未发送请求头且 leased POST 不跳转或重试，连接异常可确认后端未启动。
            lease.settlement = SettlementReceipt(True, "not_started_connector_error")
            diagnostic = {
                "request_id": lease.request_id,
                "exception_type": type(exc).__name__,
                "backend_headers_sent": False,
                "upstream_status": None,
            }
            get_logger().warning("request_connector_error {}", json.dumps(diagnostic))
            metrics = current_model_request()
            if metrics is not None:
                metrics.data.update(http_status=HTTPStatus.BAD_GATEWAY, backend_ended=True)
            raise web.HTTPBadGateway(
                text=json.dumps(error_payload(fmt, "Upstream connection failed", HTTPStatus.BAD_GATEWAY)),
                content_type="application/json",
            ) from exc
        except (asyncio.TimeoutError, TimeoutError) as exc:
            if lease is not None:
                if isinstance(exc, ConnectionTimeoutError) and not headers_sent:
                    lease.settlement = SettlementReceipt(True, "not_started_connect_timeout")
                elif self.defer_forward_timeouts:
                    lease.settlement = SettlementReceipt(False, FORWARD_TIMEOUT)
                get_logger().warning(
                    f"request_forward_timeout id={lease.request_id} "
                    f"outcome={lease.settlement.outcome if lease.settlement else 'unsettled'}"
                )
            raise

    async def _forward_stream_upstream(self, request: web.Request, resp: Any, plan: _ForwardPlan) -> _UpstreamResult:
        upstream_status = resp.status
        is_success = HTTPStatus.OK <= upstream_status < HTTPStatus.MULTIPLE_CHOICES
        trace_response = plan.trace_active and is_success
        resp_headers = _filter_response_headers(resp.headers)
        response = web.StreamResponse(status=upstream_status, headers=resp_headers)
        # If the downstream client closes the socket mid-stream, keep draining
        # upstream so the trace is still recorded in full without writing to a closed socket.
        try:
            await response.prepare(request)
        except (ConnectionError, ClientConnectionResetError):
            client_alive = False
        else:
            client_alive = True

        response_chunks: list[bytes] = []
        skip_blank_after_done = False
        async for line in resp.content:
            if trace_response:
                response_chunks.append(line)

            if (
                is_success
                and plan.clean_data is not None
                and plan.worker_req is not None
                and line.startswith(b"data: ")
                and line.strip() != b"data: [DONE]"
            ):
                try:
                    text = line.decode("utf-8")
                    data = json.loads(text[6:])
                    if isinstance(data, dict) and not is_error_payload(data) and plan.clean_data(data):
                        line = ("data: " + json.dumps(data) + "\n").encode("utf-8")
                except Exception:
                    pass

            # Delay [DONE] only while a training trace still needs to be exported.
            if trace_response and skip_blank_after_done:
                if not line.strip():
                    continue
                skip_blank_after_done = False
            if line.strip() == b"data: [DONE]":
                if trace_response:
                    skip_blank_after_done = True
                    continue
            if client_alive:
                try:
                    await response.write(line)
                except (ConnectionError, ClientConnectionResetError):
                    client_alive = False

        return _UpstreamResult(
            status=upstream_status,
            is_success=is_success,
            headers=resp_headers,
            raw_body=b"".join(response_chunks) if trace_response else b"",
            stream_response=response,
            client_alive=client_alive,
        )

    async def _forward_non_stream_upstream(self, resp: Any, plan: _ForwardPlan) -> _UpstreamResult:
        raw_response = await resp.read()
        upstream_status = resp.status
        is_success = HTTPStatus.OK <= upstream_status < HTTPStatus.MULTIPLE_CHOICES
        trace_response = plan.trace_active and is_success
        resp_headers = _filter_response_headers(resp.headers)
        parsed_non_stream: Any = None
        parse_error: Exception | None = None
        if is_success and plan.worker_req is not None and (plan.clean_data is not None or trace_response):
            try:
                parsed_non_stream = json.loads(raw_response)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                parse_error = exc
        return _UpstreamResult(
            status=upstream_status,
            is_success=is_success,
            headers=resp_headers,
            raw_body=raw_response,
            parsed_json=parsed_non_stream,
            parse_error=parse_error,
        )

    # --- Stage 4 助手 ---

    async def _run_response_trace_pipeline(
        self, plan: _ForwardPlan, upstream: _UpstreamResult, *, lease: RequestLease | None
    ) -> _TraceOutcome:
        trace_response = plan.trace_active and upstream.is_success
        skip_done = bool(plan.is_stream and not trace_response)
        if not (trace_response and plan.worker_req and plan.orig_req_body is not None):
            return _TraceOutcome(None, False, None, skip_done, 0.0)

        response_data, err_msg, skip_done = self._extract_traceable_response_data(plan, upstream, skip_done)
        if response_data is None:
            return _TraceOutcome(None, False, err_msg, skip_done, 0.0)

        # D1-A: 默认 committed=True 以兼容 AsyncMock(on_response) 单测；真实 on_response 会覆写为 seq is not None。
        response_meta: dict[str, Any] = {"audit": None, "committed": True}
        trace_start = time.perf_counter()
        try:
            await self.on_response(
                response_data,
                plan.fmt,
                plan.orig_req_body,
                lease=lease,
                forwarded_input_ids=plan.worker_req.get("input_ids"),
                routed_experts_start_len=plan.worker_req.get("routed_experts_start_len") or 0,
                is_multimodal=plan.is_multimodal,
                prepared=plan.prepared,
                response_meta=response_meta,
            )
            trace_s = time.perf_counter() - trace_start
            return _TraceOutcome(
                response_data,
                bool(response_meta.get("committed", True)),
                None,
                skip_done,
                trace_s,
                protocol_audit=response_meta.get("audit"),
            )
        except Exception as exc:
            return _TraceOutcome(
                response_data,
                False,
                f"SessionServer response hook failed: {type(exc).__name__}: {exc}",
                skip_done,
                0.0,
            )

    def _extract_traceable_response_data(
        self, plan: _ForwardPlan, upstream: _UpstreamResult, skip_done: bool
    ) -> tuple[dict[str, Any] | None, str | None, bool]:
        if plan.is_stream:
            try:
                parsed = self._parse_stream_response(upstream.raw_body, plan.fmt)
                if parsed is None:
                    raise RuntimeError("Upstream SSE stream ended without a complete response.")
                return parsed, None, skip_done
            except UpstreamResponseError:
                # 上游显式错误已透传客户端，不再包裹第二层 SessionServer 错误。
                return None, None, b"data: [DONE]" not in upstream.raw_body
            except Exception as exc:
                return None, f"SessionServer stream trace failed: {type(exc).__name__}: {exc}", True

        if upstream.parse_error is not None:
            parse_err = upstream.parse_error
            return None, f"SessionServer response trace failed: {type(parse_err).__name__}: {parse_err}", skip_done
        if not isinstance(upstream.parsed_json, dict):
            return (
                None,
                "SessionServer response trace failed: TypeError: "
                f"generation response body must be a JSON object; got {type(upstream.parsed_json).__name__}",
                skip_done,
            )
        if is_error_payload(upstream.parsed_json):
            return None, None, skip_done
        return upstream.parsed_json, None, skip_done

    # --- Stage 5 助手 ---

    def _settle_request_lease(
        self,
        lease: RequestLease | None,
        plan: _ForwardPlan,
        upstream: _UpstreamResult,
        trace_outcome: _TraceOutcome,
    ) -> _SettlementSummary:
        if lease is None:
            return _SettlementSummary(
                inject_request_id=False,
                terminal="unleased",
                backend_ended=True,
                trace_committed=trace_outcome.committed,
            )

        # 租约仅授予非流式追踪生成，response_data 非空即已通过状态码与错误载荷校验。
        complete = extract_turn_finish_reason(trace_outcome.response_data, plan.fmt) is not None
        # 已知的引擎生成前拒收属于安全结束的失败尝试，不毒化门控。
        rejected_before_generation = (
            False
            if complete or upstream.status not in (HTTPStatus.BAD_REQUEST, HTTPStatus.INTERNAL_SERVER_ERROR)
            else is_lmdeploy_pre_generation_rejection(
                upstream.status,
                upstream.raw_body,
                plan.fmt,
                is_multimodal=(
                    plan.is_multimodal
                    if plan.is_multimodal is not None
                    else is_multimodal_request(plan.orig_req_body, plan.fmt)
                ),
            )
        )
        terminal = "trace_committed" if complete and not trace_outcome.session_error_msg else "failed"
        backend_ended = complete or rejected_before_generation
        # D1-A: 已退役/废弃会话静默丢弃迟到写入时保持 HTTP 200 结算，仅观测字段准确记为 False。
        trace_committed_metric = terminal == "trace_committed" and trace_outcome.committed
        metrics = current_model_request()
        if metrics is not None:
            response_data = trace_outcome.response_data
            choices = response_data.get("choices", []) if response_data else []
            outputs = [response_data] if plan.fmt == FMT_ANTHROPIC and response_data else choices
            output_ids = [maybe_json_loads(part.get("output_ids")) for part in outputs]
            prompt_ids = (response_data or {}).get("prompt_token_ids") or (
                plan.worker_req.get("input_ids") if plan.worker_req else None
            )
            metrics.data.update(
                backend_ended=backend_ended,
                trace_committed=trace_committed_metric,
                input_tokens=len(prompt_ids) if isinstance(prompt_ids, list) else None,
                generated_tokens=sum(len(ids) for ids in output_ids)
                if output_ids and all(isinstance(ids, list) for ids in output_ids)
                else None,
                error={"code": "MODEL_RESPONSE", "phase": "model/trace", "detail": trace_outcome.session_error_msg}
                if trace_outcome.session_error_msg
                else None,
                timing={
                    "prepare_s": plan.prepare_s,
                    "forward_s": upstream.forward_s,
                    "trace_s": trace_outcome.trace_s,
                },
            )
        get_logger().info(
            f"request_terminal id={lease.request_id} outcome={terminal} backend_ended={backend_ended} "
            f"session={lease.session_id} version={lease.model_step}"
        )
        # 终态日志与指标写完后再赋值回执，门控据此判定本次请求已结清。
        lease.settlement = SettlementReceipt(backend_ended=backend_ended, outcome=terminal)
        return _SettlementSummary(
            inject_request_id=(terminal == "trace_committed"),
            terminal=terminal,
            backend_ended=backend_ended,
            trace_committed=trace_committed_metric,
        )

    # --- Stage 6 助手 ---

    async def _emit_client_response(
        self,
        plan: _ForwardPlan,
        upstream: _UpstreamResult,
        trace_outcome: _TraceOutcome,
        settlement: _SettlementSummary,
        *,
        lease: RequestLease | None,
        request_start: float,
    ) -> web.Response:
        if trace_outcome.session_error_msg:
            get_logger().error(trace_outcome.session_error_msg)
        if plan.is_stream:
            return await self._finalize_stream_response(plan, upstream, trace_outcome)
        return self._build_non_stream_response(
            plan, upstream, trace_outcome, settlement, lease=lease, request_start=request_start
        )

    async def _finalize_stream_response(
        self, plan: _ForwardPlan, upstream: _UpstreamResult, trace_outcome: _TraceOutcome
    ) -> web.Response:
        response = upstream.stream_response
        assert response is not None
        trace_response = plan.trace_active and upstream.is_success
        skip_done = trace_outcome.skip_done
        try:
            if upstream.client_alive:
                if trace_outcome.session_error_msg:
                    err_payload = error_payload(plan.fmt, trace_outcome.session_error_msg)
                    error_line = "data: " + json.dumps(err_payload, ensure_ascii=False) + "\n\n"
                    # Anthropic SSE 需带显式 event: error 行以兼容官方 SDK。
                    if plan.fmt == FMT_ANTHROPIC:
                        error_line = "event: error\n" + error_line
                    await response.write(error_line.encode("utf-8"))
                    skip_done = True
                elif trace_response and not skip_done:
                    await response.write(b"data: [DONE]\n\n")
                await response.write_eof()
        except (ConnectionError, ClientConnectionResetError):
            pass
        return response  # type: ignore[return-value]

    def _build_non_stream_response(
        self,
        plan: _ForwardPlan,
        upstream: _UpstreamResult,
        trace_outcome: _TraceOutcome,
        settlement: _SettlementSummary,
        *,
        lease: RequestLease | None,
        request_start: float,
    ) -> web.Response:
        final_raw_response = upstream.raw_body
        parsed_non_stream = upstream.parsed_json
        resp_headers = dict(upstream.headers)
        if (
            not trace_outcome.session_error_msg
            and upstream.is_success
            and isinstance(parsed_non_stream, dict)
            and not is_error_payload(parsed_non_stream)
        ):
            modified = False
            if plan.clean_data is not None:
                try:
                    modified = bool(plan.clean_data(parsed_non_stream))
                except Exception:
                    pass
            if settlement.inject_request_id and lease is not None:
                parsed_non_stream["id"] = lease.request_id
                modified = True
            enforced = self._protocol_enforcer.enforce_response(
                parsed_non_stream, fmt=plan.fmt, audit=trace_outcome.protocol_audit
            )
            if enforced.modified:
                modified = True
                for header_key, header_val in enforced.extra_headers:
                    resp_headers[header_key] = header_val
            if modified:
                final_raw_response = json.dumps(parsed_non_stream).encode("utf-8")

        if lease is not None:
            get_logger().info(
                f"request_timing id={lease.request_id} prepare_s={plan.prepare_s:.6f} "
                f"forward_s={upstream.forward_s:.6f} trace_s={trace_outcome.trace_s:.6f} "
                f"total_s={time.perf_counter() - request_start:.6f}"
            )

        if trace_outcome.session_error_msg:
            return web.json_response(error_payload(plan.fmt, trace_outcome.session_error_msg), status=500)

        return web.Response(status=upstream.status, headers=resp_headers, body=final_raw_response)

    # -------------------------------------------------------------------------
    # Layer 3: 请求 Hook（RPC #1: prepare_turn）
    # -------------------------------------------------------------------------

    @observe_phase("model/prepare")
    async def on_request(
        self,
        req_body: dict,
        fmt: str,
        *,
        trace_enabled: bool = True,
        request_state: dict[str, Any] | None = None,
    ) -> dict:
        """Normalize the request to drive the 2-RPC prefix lookup and TITO
        input.

        Evaluate path (``trace_enabled=False``) forwards the request unchanged
        except for parameter-name hygiene. Trace path makes exactly one
        ``prepare_turn`` Store RPC and stores the frozen PreparedTurn handle.
        """
        if not trace_enabled:
            return build_passthrough_request(
                req_body,
                enable_return_routed_experts=self.enable_return_routed_experts,
            )

        session_id = req_body["session_id"]
        ctx = self._parse_trace_request(req_body, fmt)
        if request_state is not None:
            request_state["is_multimodal"] = ctx.is_multimodal

        # RPC #1：只读语义前缀匹配，跨进程仅返回 int32 打包 PrefixMatch。
        match = await self.store.prepare_turn.remote(
            session_id,
            messages=list(ctx.messages),
            tools=ctx.tools,
            template_args=ctx.template_args,
            media_keys=ctx.media_keys,
            require_multimodal_eligible=ctx.is_multimodal,
        )
        if match.rejected_phase is not None:
            # 已退役/废弃会话统一映射为 HTTP 410。
            raise SessionRetiredError(f"Agent session {session_id} is {match.rejected_phase.value}")

        if ctx.is_multimodal:
            prepared, worker_req = await self._prepare_multimodal_turn(req_body, fmt, session_id, ctx, match)
        else:
            prepared, input_ids = await asyncio.to_thread(self._prepare_text_turn, session_id, ctx, match)
            prefix_len = prepared.prefix_token_count if prepared.prefix_routed else 0
            worker_req = self._build_worker_request(
                req_body, fmt=fmt, routed_experts_prefix_len=prefix_len, input_ids=input_ids, messages=[]
            )
        metrics = current_model_request()
        if metrics is not None:
            metrics.data["trace_parent_seq"] = prepared.parent_seq
            metrics.data["trace_mismatch_reason"] = prepared.mismatch_reason
        if request_state is not None:
            request_state["prepared"] = prepared
        else:
            self._stash_pending_prepared(session_id, prepared)
        return worker_req

    def _parse_trace_request(self, req_body: dict, fmt: str, *, skip_images: bool = False) -> _TraceRequest:
        """解析 OpenAI / Anthropic 请求并规范化消息（过滤 stop word、排序并行工具结果、脱敏多模态 URL）。"""
        if fmt == FMT_ANTHROPIC:
            try:
                openai_messages, openai_tools = anthropic_request_to_openai(
                    req_body, merge_inline_system=self._merge_anthropic_system
                )
            except ValueError as exc:
                raise BadRequestError(str(exc)) from exc
        else:
            # F2: 在并行工具重排前校验 messages 为 list[dict]，防止非 dict/缺失键触发 500。
            raw_messages = req_body.get("messages")
            if not isinstance(raw_messages, list) or not all(isinstance(m, dict) for m in raw_messages):
                raise BadRequestError("Training trace messages must be a list of objects")
            openai_messages = raw_messages
            openai_tools = req_body.get("tools", None)

        openai_messages = self._turn_codec.normalize_incoming_messages(openai_messages)

        images: list[str] = []
        if not skip_images:
            try:
                images = collect_image_data(openai_messages)
            except ValueError as exc:
                raise BadRequestError(str(exc)) from exc
            if fmt == FMT_ANTHROPIC and count_anthropic_image_blocks(req_body.get("messages")) != len(images):
                raise BadRequestError(
                    "Anthropic multimodal training traces require valid non-empty base64 image blocks"
                )
            if images and (
                req_body.get("stream") or req_body.get("mm_processor_kwargs") or req_body.get("media_io_kwargs")
            ):
                raise BadRequestError(
                    "Multimodal training traces require non-stream generation with default image processing"
                )

        render_options = resolve_render_options(req_body, fmt)
        if images:
            # 跨 Ray RPC 仅传 sha256 摘要键，避免原始 base64 进入 Store Actor。
            messages, media_keys = image_trace_metadata(openai_messages)
        else:
            messages, media_keys = openai_messages, []
        return _TraceRequest(
            messages=tuple(messages),
            tools=openai_tools,
            template_args=render_options,
            images=tuple(images),
            media_keys=tuple(media_keys),
            is_multimodal=bool(images),
        )

    def _prepare_text_turn(
        self, session_id: str, ctx: _TraceRequest, match: PrefixMatch
    ) -> tuple[PreparedTurn, list[int]]:
        """纯文本 on_request：复用父真实 token 前缀，只渲染编码新增 delta。"""
        messages = list(ctx.messages)
        codec = self._turn_codec
        parent_seq = match.parent_seq
        mismatch_reason = match.mismatch_reason
        prefix_ids: list[int] = []
        delta_text = ""
        if parent_seq is not None:
            try:
                # 以存储的 parent_messages 渲染基线，ClaudeCode 命中键序/默认值宽松等价时仍精确复用父 token。
                delta_ids_tuple, delta_text = codec.encode_delta_with_text(
                    parent_messages=match.parent_messages,
                    parent_finish_reason=match.parent_finish_reason,
                    parent_shared_stop_text=match.shared_stop_text,
                    delta_messages=messages[match.matched_message_count :],
                    tools=ctx.tools,
                    template_args=ctx.template_args,
                )
                prefix_ids = unpack_token_ids(match.token_ids_bytes)
                delta_ids = list(delta_ids_tuple)
            except (TemplateError, TypeError, ValueError):
                # 模板未保留父渲染前缀时平滑回退无父全量编码。
                parent_seq = None
                mismatch_reason = "template_prefix_not_preserved"
                delta_ids = list(
                    codec.encode_full(messages=messages, tools=ctx.tools, template_args=ctx.template_args)
                )
        else:
            delta_ids = list(codec.encode_full(messages=messages, tools=ctx.tools, template_args=ctx.template_args))

        input_ids = [*prefix_ids, *delta_ids] if parent_seq is not None else delta_ids
        prepared = PreparedTurn.from_match(
            session_id,
            ctx,
            match if parent_seq is not None else None,
            prefix_ids=tuple(prefix_ids) if parent_seq is not None else (),
            delta_text=delta_text,
            delta_token_ids=tuple(delta_ids),
            session_has_nodes=match.has_committed_nodes,
            mismatch_reason=mismatch_reason,
        )
        return prepared, input_ids

    async def _prepare_multimodal_turn(
        self, req_body: dict, fmt: str, session_id: str, ctx: _TraceRequest, match: PrefixMatch
    ) -> tuple[PreparedTurn, dict]:
        """多模态 on_request：可复用父前缀时折叠图像 span 并发送 TITO，否则平滑回退 passthrough。"""
        prefix_ids = tuple(unpack_token_ids(match.token_ids_bytes)) if match.parent_seq is not None else ()
        prepared = PreparedTurn.from_match(
            session_id,
            ctx,
            match if match.parent_seq is not None else None,
            prefix_ids=prefix_ids,
            session_has_nodes=match.has_committed_nodes,
            mismatch_reason=match.mismatch_reason,
        )
        image_token_id = self.multimodal_trace_image_token_id
        if image_token_id is not None and prepared.parent_seq is not None and prepared.prefix_multimodal_eligible:
            delta_messages = list(ctx.messages)[match.matched_message_count :]
            built = await asyncio.to_thread(
                self._turn_codec.build_multimodal_tito,
                prefix_ids=prepared.prefix_token_ids,
                matched_images=prepared.matched_media_count,
                parent_messages=match.parent_messages,
                parent_finish_reason=match.parent_finish_reason,
                parent_shared_stop_text=match.shared_stop_text,
                delta_messages=delta_messages,
                tools=ctx.tools,
                template_args=ctx.template_args,
                total_images=len(ctx.images),
            )
            if built is not None:
                input_ids, delta_text, delta_ids = built
                prepared = replace(prepared, delta_text=delta_text, delta_token_ids=tuple(delta_ids))
                prefix_len = prepared.prefix_token_count if prepared.prefix_routed else 0
                return prepared, self._build_worker_request(
                    req_body,
                    fmt=fmt,
                    routed_experts_prefix_len=prefix_len,
                    input_ids=input_ids,
                    image_data=list(ctx.images),
                    messages=[],
                )
        return prepared, self._build_worker_request(req_body)

    def _stash_pending_prepared(self, session_id: str, prepared: PreparedTurn) -> None:
        pending = self._get_pending_prepared()
        pending[session_id] = prepared
        pending.move_to_end(session_id)
        while len(pending) > 1024:
            pending.popitem(last=False)

    # -------------------------------------------------------------------------
    # Layer 4: 响应 Hook 与落盘（RPC #2: commit_turn）
    # -------------------------------------------------------------------------

    @observe_phase("model/trace")
    async def on_response(
        self,
        worker_resp: dict,
        fmt: str,
        orig_req_body: dict,
        *,
        routed_experts_start_len: int = 0,
        forwarded_input_ids: list[int] | None = None,
        lease: RequestLease | None = None,
        is_multimodal: bool | None = None,
        prepared: PreparedTurn | None = None,
        response_meta: dict[str, Any] | None = None,
    ) -> dict:
        """Trace the assistant turn into trace_store with a single commit_turn
        RPC."""
        # F3: 单次 extract_assistant_turn 完成终态、output_ids、logprob 校验与尾停机符剥离。
        require_complete = lease is not None or worker_resp.get("stop_reason") == "pause_turn"
        artifact = extract_assistant_turn(
            worker_resp,
            fmt=fmt,
            strip_fn=self._turn_codec.strip_assistant_response,
            require_complete_finish=require_complete,
        )

        session_id = orig_req_body["session_id"]
        prepared = await self._resolve_prepared_turn(
            session_id,
            orig_req_body,
            fmt,
            is_multimodal=is_multimodal,
            prepared=prepared,
        )

        prompt_ids = (
            worker_resp.get("prompt_token_ids")
            or forwarded_input_ids
            or [*prepared.prefix_token_ids, *prepared.delta_token_ids]
        )
        protocol_audit = self._protocol_enforcer.audit_turn(
            output_ids=artifact.output_ids,
            prompt_ids=prompt_ids,
            tools=prepared.tools,
            finish_reason=artifact.finish_reason,
        )

        images = (
            []
            if is_multimodal is False
            else (list(prepared.images) if prepared.is_multimodal or prepared.images else [])
        )
        if images:
            committed = await self._commit_multimodal_turn(
                session_id=session_id,
                worker_resp=worker_resp,
                prepared=prepared,
                lease=lease,
                routed_experts_start_len=routed_experts_start_len,
                artifact=artifact,
                images=images,
                protocol_audit=protocol_audit,
            )
        else:
            committed = await self._commit_text_turn(
                session_id=session_id,
                orig_req_body=orig_req_body,
                worker_resp=worker_resp,
                prepared=prepared,
                lease=lease,
                routed_experts_start_len=routed_experts_start_len,
                forwarded_input_ids=forwarded_input_ids,
                artifact=artifact,
                protocol_audit=protocol_audit,
            )

        if response_meta is not None:
            response_meta["audit"] = protocol_audit
            response_meta["committed"] = committed
        pending = self.__dict__.get("_pending_prepared")
        if pending is not None:
            pending.pop(session_id, None)
        return worker_resp

    async def _resolve_prepared_turn(
        self,
        session_id: str,
        orig_req_body: dict,
        fmt: str,
        *,
        is_multimodal: bool | None,
        prepared: PreparedTurn | None,
    ) -> PreparedTurn:
        if prepared is not None:
            return prepared
        pending = self.__dict__.get("_pending_prepared")
        cached = pending.get(session_id) if pending is not None else None
        ctx = self._parse_trace_request(orig_req_body, fmt, skip_images=is_multimodal is False)
        # F3: 冻结 _TraceRequest 直接比对，取代 6 字段手写比对。
        if cached is not None and cached.request == ctx:
            return cached
        return await asyncio.to_thread(self._build_local_prepared_turn, session_id, ctx)

    def _build_local_prepared_turn(self, session_id: str, ctx: _TraceRequest) -> PreparedTurn:
        """本地构造兜底 PreparedTurn（零 Store RPC），兼容无 on_request 直接单测。"""
        if ctx.is_multimodal:
            return PreparedTurn.from_match(session_id, ctx, None)
        full_ids = self._turn_codec.encode_full(
            messages=list(ctx.messages), tools=ctx.tools, template_args=ctx.template_args
        )
        return PreparedTurn.from_match(session_id, ctx, None, delta_token_ids=full_ids)

    async def _commit_text_turn(
        self,
        *,
        session_id: str,
        orig_req_body: dict,
        worker_resp: dict,
        prepared: PreparedTurn,
        lease: RequestLease | None,
        routed_experts_start_len: int,
        forwarded_input_ids: list[int] | None,
        artifact: AssistantTurnArtifact,
        protocol_audit: TurnProtocolAudit | None = None,
    ) -> bool:
        """纯文本提交：解码 R3 -> 判定多模态资格 -> 计算共享停机符 -> 单次 commit_turn。"""
        delta_ids = list(prepared.delta_token_ids)
        output_token_ids = list(artifact.output_ids)
        assistant_msg = artifact.assistant_message
        prefix_len = prepared.prefix_token_count
        require_r3 = self.enable_return_routed_experts and (
            lease is not None or bool_request_value(orig_req_body.get("return_routed_experts"), True)
        )

        # 1. 解码并校验 R3 路由及增量偏移
        decoded_routes = await self._decode_and_validate_routes(
            raw_routed_expert=artifact.raw_routed_experts,
            total_tokens=prefix_len + len(delta_ids) + len(output_token_ids),
            routed_experts_start_len=routed_experts_start_len,
            matched_prefix_len=prefix_len,
            prefix_routed=prepared.prefix_routed,
            require_routed_experts=require_r3,
            require_3d=False,
        )

        # 2. 评估是否具备多模态 TITO 纯文本前缀复用资格
        multimodal_prefix_eligible = (
            lease is not None
            and self.multimodal_trace_image_token_id is not None
            and (decoded_routes.routes is None or decoded_routes.expert_layout is not None)
            and self._is_text_turn_multimodal_eligible(
                prompt_receipts=(worker_resp.get("prompt_token_ids"), forwarded_input_ids),
                prepared=prepared,
                delta_ids=delta_ids,
                output_token_ids=output_token_ids,
                expert_layout=decoded_routes.expert_layout,
            )
        )

        # 3. 判定共享停机符（无尾随特殊 token 或探针命中缓存走同步快路径，未命中切线程渲染）
        shared_stop_text = self._turn_codec.cached_shared_stop_text(
            assistant_msg=assistant_msg,
            tools=prepared.tools,
            template_args=prepared.template_args,
            output_ids=output_token_ids,
            finish_reason=artifact.finish_reason,
        )
        if shared_stop_text is None:
            shared_stop_text = await asyncio.to_thread(
                self._turn_codec.compute_shared_stop_text,
                messages=[*prepared.messages, assistant_msg],
                tools=prepared.tools,
                template_args=prepared.template_args,
                output_ids=output_token_ids,
                finish_reason=artifact.finish_reason,
            )

        # 4. 构造 TurnNode 并执行 RPC #2
        routes_for_commit = decoded_routes.slice_for_commit()
        expert_ref = ray.put(routes_for_commit) if routes_for_commit is not None else None
        node_payload = TurnNode.build_unsequenced(
            request_id=lease.request_id if lease is not None else None,
            parent_seq=prepared.parent_seq,
            model_step=lease.model_step if lease is not None else None,
            prompt_delta_ids=tuple(delta_ids),
            completion_ids=artifact.output_ids,
            completion_logprobs=artifact.output_logprobs,
            expert_ref=expert_ref,
            expert_layout=decoded_routes.expert_layout,
            routed_experts_shared=lease is not None,
            delta_messages=(*prepared.messages[prepared.matched_message_count :], assistant_msg),
            tools=prepared.tools,
            template_args=prepared.template_args,
            media_keys=(),
            media_data=(),
            finish_reason=artifact.finish_reason,
            tool_call_count=artifact.tool_call_count,
            shared_stop_text=shared_stop_text,
            committed_at=time.time(),
            multimodal_prefix_eligible=multimodal_prefix_eligible,
            protocol_audit=protocol_audit,
        )
        seq = await self.store.commit_turn.remote(session_id, node_payload)
        return seq is not None

    async def _commit_multimodal_turn(
        self,
        *,
        session_id: str,
        worker_resp: dict,
        prepared: PreparedTurn,
        lease: RequestLease | None,
        routed_experts_start_len: int,
        artifact: AssistantTurnArtifact,
        images: list[str],
        protocol_audit: TurnProtocolAudit | None = None,
    ) -> bool:
        """多模态提交：校验响应与图像 span -> 解码 3D R3 -> 决策父挂接 -> 渲染停机符 -> 单次
        commit_turn。"""
        output_token_ids = list(artifact.output_ids)
        assistant_msg = artifact.assistant_message

        # 1. 校验租约、prompt_token_ids、无泄漏图像占位符与逐图 span
        prompt_ids, spans = self._validate_multimodal_response(
            worker_resp=worker_resp,
            lease=lease,
            output_token_ids=output_token_ids,
            assistant_msg=assistant_msg,
            prepared=prepared,
            images=images,
        )
        assert lease is not None

        # 2. 解码 3D R3 路由（父挂接偏移在 Step 3 确定后统一校验）
        decoded_routes = await self._decode_and_validate_routes(
            raw_routed_expert=artifact.raw_routed_experts,
            total_tokens=len(prompt_ids) + len(output_token_ids),
            routed_experts_start_len=routed_experts_start_len,
            matched_prefix_len=None,
            prefix_routed=prepared.prefix_routed,
            require_routed_experts=self.enable_return_routed_experts,
            require_3d=True,
        )

        # 3. 判定父前缀挂接或独立根，并对称校验增量 R3 偏移（含 F3 prefix_routed 守卫）
        attachment = self._resolve_multimodal_parent_attachment(
            prepared=prepared,
            prompt_ids=prompt_ids,
            spans=spans,
            expert_layout=decoded_routes.expert_layout,
            routed_experts_start_len=routed_experts_start_len,
        )
        route_base = 0 if routed_experts_start_len else attachment.matched_len
        routes_for_commit = decoded_routes.slice_for_commit(route_base)

        # 4. 离环渲染完整对话并计算共享停机符
        rendered_prompt = await asyncio.to_thread(
            self._turn_codec.try_render_messages,
            [*prepared.messages, assistant_msg],
            tools=prepared.tools,
            template_args=prepared.template_args,
            add_generation_prompt=False,
        )
        shared_stop_text = self._turn_codec.shared_stop_text(
            output_token_ids,
            artifact.finish_reason,
            rendered_prompt,
        )

        # 5. 构造 TurnNode 并执行 RPC #2
        expert_ref = ray.put(routes_for_commit) if routes_for_commit is not None else None
        node_payload = TurnNode.build_unsequenced(
            request_id=lease.request_id,
            parent_seq=attachment.parent_seq,
            model_step=lease.model_step,
            prompt_delta_ids=tuple(prompt_ids[attachment.matched_len :]),
            completion_ids=artifact.output_ids,
            completion_logprobs=artifact.output_logprobs,
            expert_ref=expert_ref,
            expert_layout=decoded_routes.expert_layout,
            routed_experts_shared=True,
            delta_messages=(*prepared.messages[attachment.matched_messages :], assistant_msg),
            tools=prepared.tools,
            template_args=prepared.template_args,
            media_keys=tuple(prepared.media_keys[attachment.matched_images :]),
            media_data=tuple(images[attachment.matched_images :]),
            finish_reason=artifact.finish_reason,
            tool_call_count=artifact.tool_call_count,
            shared_stop_text=shared_stop_text,
            committed_at=time.time(),
            multimodal_prefix_eligible=True,
            template_rendered=rendered_prompt is not None,
            protocol_audit=protocol_audit,
        )
        seq = await self.store.commit_turn.remote(session_id, node_payload)
        return seq is not None

    def _validate_multimodal_response(
        self,
        *,
        worker_resp: dict,
        lease: RequestLease | None,
        output_token_ids: list[int],
        assistant_msg: dict,
        prepared: PreparedTurn,
        images: list[str],
    ) -> tuple[list[int], list[tuple[int, int]]]:
        image_token_id = self.multimodal_trace_image_token_id
        if lease is None or image_token_id is None:
            raise RuntimeError("Multimodal traces require a SessionServer request lease and image_token_id")
        prompt_ids = worker_resp.get("prompt_token_ids")
        if (
            not isinstance(prompt_ids, list)
            or not prompt_ids
            or any(type(t) is not int or t < 0 for t in (*prompt_ids, *output_token_ids))
        ):
            raise RuntimeError("Multimodal traces require actual prompt_token_ids and output_ids from the backend")
        if image_token_id in output_token_ids:
            raise ValueError("Native multimodal response contains an image placeholder without replayable image data")
        _, assistant_keys = image_trace_metadata([assistant_msg])
        if assistant_keys or len(prepared.media_keys) != len(images):
            raise ValueError("Native multimodal response adds unsupported image data")
        spans = image_token_spans(prompt_ids, image_token_id, len(images))
        return prompt_ids, spans

    def _resolve_multimodal_parent_attachment(
        self,
        *,
        prepared: PreparedTurn,
        prompt_ids: list[int],
        spans: list[tuple[int, int]],
        expert_layout: tuple[int, int, str] | None,
        routed_experts_start_len: int,
    ) -> _MultimodalAttachment:
        use_parent = prepared.parent_seq is not None
        img_end = 0
        if use_parent:
            prefix_ids = list(prepared.prefix_token_ids)
            image_ends = [end for _, end in spans]
            img_end = bisect_right(image_ends, len(prefix_ids))
            boundary_ok = not (img_end < len(spans) and spans[img_end][0] < len(prefix_ids))
            if (
                not prepared.prefix_multimodal_eligible
                or prepared.prefix_expert_layout != expert_layout
                or prompt_ids[: len(prefix_ids)] != prefix_ids
                or not boundary_ok
                or img_end != prepared.matched_media_count
            ):
                use_parent = False

        if not use_parent:
            self._validate_incremental_r3_offset(
                routed_experts_start_len,
                expected_prefix_len=len(prepared.prefix_token_ids),
                prefix_routed=prepared.prefix_routed,
                allow_incremental=False,
                kind="multimodal",
            )
            return _MultimodalAttachment(parent_seq=None, matched_len=0, matched_messages=0, matched_images=0)

        matched_len = len(prepared.prefix_token_ids)
        self._validate_incremental_r3_offset(
            routed_experts_start_len,
            expected_prefix_len=matched_len,
            prefix_routed=prepared.prefix_routed,
            allow_incremental=True,
            kind="multimodal",
        )
        return _MultimodalAttachment(
            parent_seq=prepared.parent_seq,
            matched_len=matched_len,
            matched_messages=prepared.matched_message_count,
            matched_images=img_end,
        )

    # -------------------------------------------------------------------------
    # Layer 5: 共享 R3 助手与既有测试兼容薄委托
    # -------------------------------------------------------------------------

    async def _decode_and_validate_routes(
        self,
        *,
        raw_routed_expert: Any,
        total_tokens: int,
        routed_experts_start_len: int,
        matched_prefix_len: int | None,
        prefix_routed: bool,
        require_routed_experts: bool,
        require_3d: bool,
    ) -> _DecodedRoutes:
        routes = await self._decode_trace_routed_experts(
            raw_routed_expert,
            total_tokens,
            routed_experts_start_len,
            require_routed_experts,
            require_3d=require_3d,
        )
        if routes is None:
            return _DecodedRoutes(routes=None, route_base=matched_prefix_len or 0, expert_layout=None)
        if matched_prefix_len is not None:
            self._validate_incremental_r3_offset(
                routed_experts_start_len,
                expected_prefix_len=matched_prefix_len,
                prefix_routed=prefix_routed,
                allow_incremental=True,
                kind="text",
            )
        route_base = 0 if routed_experts_start_len else (matched_prefix_len or 0)
        expert_layout = (
            (routes.shape[1], routes.shape[2], routes.dtype.str)
            if routes.ndim == 3 and all(routes.shape[1:])
            else None
        )
        return _DecodedRoutes(routes=routes, route_base=route_base, expert_layout=expert_layout)

    @staticmethod
    def _validate_incremental_r3_offset(
        routed_experts_start_len: int,
        *,
        expected_prefix_len: int,
        prefix_routed: bool,
        allow_incremental: bool,
        kind: Literal["text", "multimodal"],
    ) -> None:
        if not routed_experts_start_len:
            return
        expected_start = routed_expert_row_count(expected_prefix_len)
        if not allow_incremental or routed_experts_start_len != expected_start or not prefix_routed:
            prefix_label = "multimodal trace prefix" if kind == "multimodal" else "trace prefix"
            raise ValueError(
                f"Incremental R3 requires an unchanged, complete {prefix_label}: "
                f"start_len={routed_experts_start_len}, "
                f"expected_start_len={expected_start}, "
                f"prefix_routed={prefix_routed}"
            )

    async def _decode_trace_routed_experts(
        self,
        raw_routed_expert: Any,
        total_tokens: int,
        routed_experts_start_len: int,
        require_routed_experts: bool,
        *,
        require_3d: bool = False,
    ) -> np.ndarray | None:
        if raw_routed_expert is None:
            if require_routed_experts:
                raise RuntimeError(
                    "SessionServer response is missing routed_experts, but enable_return_routed_experts is True."
                )
            return None
        routes = await self._decode_routed_experts(raw_routed_expert)
        expected_len = routed_expert_row_count(total_tokens) - routed_experts_start_len
        if len(routes) != expected_len or (require_3d and (routes.ndim != 3 or not all(routes.shape[1:]))):
            raise ValueError(
                "R3 response shape does not match the expected token count: "
                f"actual={len(routes)}, expected={expected_len}, "
                f"start_len={routed_experts_start_len}, total_tokens={total_tokens}, shape={routes.shape}"
            )
        if not routed_experts_start_len and (len(routes) > 0 or require_3d):
            routes = np.concatenate([np.zeros((1, *routes.shape[1:]), dtype=routes.dtype), routes], axis=0)
        return routes

    async def _decode_routed_experts(self, routed_experts: Any) -> np.ndarray:
        if isinstance(routed_experts, str):
            return await fetch_lmdeploy_routes(self, routed_experts)
        return np.asarray(routed_experts)

    def _is_text_turn_multimodal_eligible(
        self,
        *,
        prompt_receipts: tuple[Any, ...],
        prepared: PreparedTurn,
        delta_ids: list[int],
        output_token_ids: list[int],
        expert_layout: tuple[int, int, str] | None,
    ) -> bool:
        """Return whether a committed plain-text turn is safe to reuse as a
        multimodal TITO prefix."""
        image_token_id = self.multimodal_trace_image_token_id
        receipts = [r for r in prompt_receipts if r is not None]
        prefix_ids = list(prepared.prefix_token_ids) if prepared.parent_seq is not None else []
        expected_ids = [*prefix_ids, *delta_ids]
        if (
            not receipts
            or any(r != expected_ids for r in receipts)
            or (image_token_id is not None and image_token_id in expected_ids)
            or (image_token_id is not None and image_token_id in output_token_ids)
        ):
            return False
        if prepared.parent_seq is None:
            # 首次请求允许成为纯文本前缀；历史已提交但语义失配（改写 tool_call_id/tools）时保守不授资格。
            if prepared.session_has_nodes:
                return False
        else:
            if not prepared.prefix_multimodal_eligible:
                return False
            if prepared.prefix_expert_layout != expert_layout:
                return False
        return True

    def _build_worker_request(
        self,
        req_body: dict,
        *,
        fmt: str | None = None,
        routed_experts_prefix_len: int = 0,
        **extra: Any,
    ) -> dict:
        return build_worker_request(
            req_body,
            fmt=fmt,
            enable_return_routed_experts=self.enable_return_routed_experts,
            supports_routed_experts_start_len=self.supports_routed_experts_start_len,
            routed_experts_prefix_len=routed_experts_prefix_len,
            **extra,
        )

    def _build_data_cleaner(
        self, fmt: str, *, orig_return_logprob: bool, orig_return_token_ids: bool, orig_return_routed_experts: bool
    ):
        """薄委托协议层响应清洗器，兼容既有单测调用。"""
        return build_data_cleaner(
            fmt,
            orig_return_logprob=orig_return_logprob,
            orig_return_token_ids=orig_return_token_ids,
            orig_return_routed_experts=orig_return_routed_experts,
            stop_words=self._active_stop_words,
        )

    @staticmethod
    def _parse_stream_response(raw: bytes, fmt: str) -> Optional[dict]:
        return parse_stream_response(raw, fmt)

    @staticmethod
    def _parse_anthropic_stream(events: list[dict]) -> Optional[dict]:
        return parse_anthropic_stream(events)


class SessionServerActor:
    """Ray actor wrapper that owns one SessionServer instance."""

    def __init__(
        self,
        worker_base_url: str,
        tokenizer_path: str,
        host: str,
        port: int,
        request_timeout: float,
        enable_return_routed_experts: bool = False,
        supports_routed_experts_start_len: bool = False,
        cross_weight_update_rollout: CrossWeightUpdateRolloutConfig | None = None,
        defer_forward_timeouts: bool = False,
        observation_dir: str | None = None,
        run_id: str | None = None,
        *,
        client_max_size: int = DEFAULT_SESSION_HTTP_MAX_BODY_BYTES,
        multimodal_trace_image_token_id: int | None = None,
        trace_store_matcher: MessageMatcher | Literal["strict", "claude_code"] | None = None,
        tool_protocol_enforcement: ProtocolEnforcementMode = "off",
        tool_protocol_family: ToolProtocolFamily = "none",
    ):
        self.client_max_size = validate_client_max_size(client_max_size)
        self.worker_base_url = worker_base_url
        self.tokenizer_path = tokenizer_path
        self.host = host
        self.port = port
        self.request_timeout = request_timeout
        self.enable_return_routed_experts = enable_return_routed_experts
        self.supports_routed_experts_start_len = supports_routed_experts_start_len
        self.defer_forward_timeouts = defer_forward_timeouts
        self.cross_weight_update_rollout = cross_weight_update_rollout
        self.observation_dir = observation_dir
        self.run_id = run_id
        self.multimodal_trace_image_token_id = multimodal_trace_image_token_id
        self.trace_store_matcher = trace_store_matcher
        self.tool_protocol_enforcement = tool_protocol_enforcement
        self.tool_protocol_family = tool_protocol_family
        self.server: SessionServer | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def start(self) -> str:
        if self.server is not None:
            return self.url

        self.server = SessionServer(
            worker_base_url=self.worker_base_url,
            tokenizer_path=self.tokenizer_path,
            host=self.host,
            port=self.port,
            request_timeout=self.request_timeout,
            enable_return_routed_experts=self.enable_return_routed_experts,
            supports_routed_experts_start_len=self.supports_routed_experts_start_len,
            cross_weight_update_rollout=self.cross_weight_update_rollout,
            defer_forward_timeouts=self.defer_forward_timeouts,
            observation_dir=self.observation_dir,
            run_id=self.run_id,
            client_max_size=self.client_max_size,
            multimodal_trace_image_token_id=self.multimodal_trace_image_token_id,
            trace_store_matcher=self.trace_store_matcher,
            tool_protocol_enforcement=self.tool_protocol_enforcement,
            tool_protocol_family=self.tool_protocol_family,
        )
        await self.server.start()
        return self.server.url

    def _gate(self) -> RequestGate:
        if self.server is None or self.server.request_gate is None:
            raise RuntimeError("cross-weight-update rollout gate is not enabled")
        return self.server.request_gate

    async def request_status(self) -> dict:
        return self._gate().snapshot()

    async def finish_agent_session(self, session_id: str, timeout: float) -> None:
        # 单机 Actor 仅退休并排空本机 RequestGate；共享 TraceStore 封口由 RolloutController 在全集群排空后统一执行。
        await self._gate().finish_agent_session(session_id, timeout)

    async def seal_requests(self, epoch: int) -> None:
        await self._gate().seal(epoch)

    async def close_requests(self) -> None:
        await self._gate().close()

    async def drain_requests(self, timeout: float) -> dict:
        return await self._gate().drain(timeout)

    async def confirm_offload(self, epoch: int) -> None:
        await self._gate().confirm_offload(epoch)

    async def install_request_version(self, epoch: int, model_step: int) -> None:
        await self._gate().install_version(epoch, model_step)

    async def reopen_requests(self, epoch: int) -> None:
        await self._gate().reopen(epoch)

    async def stop(self) -> None:
        if self.server is not None:
            await self.server.stop()
            self.server = None
        runtime = current_trace_runtime()
        if runtime is not None and runtime.mode == "inherited":
            # The rollout worker kills this actor after stop returns. Drain its trace queue here.
            await asyncio.to_thread(close_trace)
