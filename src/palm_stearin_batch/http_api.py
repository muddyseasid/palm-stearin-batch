"""Prefix-dispatched ThreadingHTTPServer API for palm stearin batch operations."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs as urllib_parse_qs
from urllib.parse import urlparse

from palm_stearin_batch.crystallizer_intake import SlurryReading
from palm_stearin_batch.palm_version_store import (
    IdempotencyMismatchError,
    RevisionConflictError,
    UnknownRevisionError,
)
from palm_stearin_batch.pipeline import PalmStearinPipeline
from palm_stearin_batch.resume_batch_session import (
    ResumeBatchService,
    ResumeSessionConflictError,
    ResumeSessionStateError,
)
from palm_stearin_batch.stearin_parity_audit import (
    StearinParityAuditor,
    build_synthetic_slurry_lot,
)

ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule revision probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/slurry/commit", "summary": "Commit a crystallizer slurry lot"},
    {
        "method": "POST",
        "path": "/api/v1/slurry/session/open",
        "summary": "Open a resumable, revision-fenced sharded batch session",
    },
    {
        "method": "POST",
        "path": "/api/v1/slurry/session/stage",
        "summary": "Stage one slurry fragment without advancing the rule revision",
    },
    {
        "method": "POST",
        "path": "/api/v1/slurry/session/finalize",
        "summary": "Reassemble staged fragments and book the lot with whole-batch parity",
    },
    {
        "method": "GET",
        "path": "/api/v1/slurry/session/status",
        "summary": "Inspect a resumable session, its fragments, and rejection totals",
    },
    {"method": "GET", "path": "/api/v1/store/snapshot", "summary": "Inspect WAL store and model state"},
    {"method": "POST", "path": "/api/v1/store/rollback", "summary": "Roll back rule revision atomically"},
    {"method": "POST", "path": "/api/v1/audit/parity", "summary": "Execute six-mode parity audit"},
    {"method": "POST", "path": "/api/v1/audit/resume-parity", "summary": "Verify fragmented resume booking equals whole batch"},
)


class StearinAPIDispatcher:
    """Socket-free prefix dispatcher handling JSON requests against PalmStearinPipeline."""

    def __init__(
        self,
        pipeline: PalmStearinPipeline,
        auditor: StearinParityAuditor | None = None,
        resume_service: ResumeBatchService | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._auditor = auditor or StearinParityAuditor()
        self._resume_service = resume_service or ResumeBatchService(pipeline)

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request by method and path prefix into a status and JSON body."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "palm_stearin_batch",
                "active_revision": self._pipeline.active_revision,
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK, {
                "service": "palm_stearin_batch",
                "routes": list(ROUTES_CATALOG),
            }

        if path.startswith("/api/v1/slurry/"):
            query = urlparse(raw_path).query
            return self._dispatch_slurry_prefix(upper_method, path, body_bytes, query)

        if path.startswith("/api/v1/store/"):
            return self._dispatch_store_prefix(upper_method, path, body_bytes)

        if path.startswith("/api/v1/audit/"):
            return self._dispatch_audit_prefix(upper_method, path, body_bytes)

        return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path}

    def _parse_json(self, body_bytes: bytes) -> dict[str, Any]:
        """Parse UTF-8 JSON request body, defaulting empty payload to empty dict."""
        if not body_bytes:
            return {}
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _dispatch_slurry_prefix(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        query: str = "",
    ) -> tuple[int, dict[str, Any]]:
        """Handle /api/v1/slurry/* endpoints."""
        if method == "POST" and path == "/api/v1/slurry/commit":
            try:
                payload = self._parse_json(body_bytes)
                lot_key = str(payload.get("lot_key", "")).strip()
                if not lot_key:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_lot_key"}
                readings = payload.get("readings")
                if not isinstance(readings, list) or not readings:
                    return HTTPStatus.BAD_REQUEST, {"error": "readings_must_be_non_empty_list"}
                expected_rev = payload.get("expected_revision")
                cutoff_ts = payload.get("cutoff_ts")
                mb_size = payload.get("micro_batch_size")
                result = self._pipeline.commit_slurry_lot(
                    raw_readings=readings,
                    lot_key=lot_key,
                    expected_revision=int(expected_rev) if expected_rev is not None else None,
                    cutoff_ts=int(cutoff_ts) if cutoff_ts is not None else None,
                    micro_batch_size=int(mb_size) if mb_size is not None else None,
                )
                return HTTPStatus.OK, result
            except (RevisionConflictError, IdempotencyMismatchError) as exc:
                return HTTPStatus.CONFLICT, {"error": type(exc).__name__, "detail": str(exc)}
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": str(exc)}

        if path.startswith("/api/v1/slurry/session/"):
            return self._dispatch_resume_session(method, path, body_bytes, query)
        return HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method_not_allowed", "path": path}

    def _dispatch_resume_session(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        query: str = "",
    ) -> tuple[int, dict[str, Any]]:
        """Handle resumable sharded batch session endpoints under /api/v1/slurry/session/*."""
        service = self._resume_service
        try:
            if method == "POST" and path == "/api/v1/slurry/session/open":
                payload = self._parse_json(body_bytes)
                lot_key = str(payload.get("lot_key", "")).strip()
                if not lot_key:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_lot_key"}
                expected = payload.get("expected_revision")
                cutoff = payload.get("cutoff_ts")
                expected_items = payload.get("expected_item_count")
                fragment_size = payload.get("target_fragment_size")
                reference = payload.get("reference_readings")
                view = service.open_session(
                    lot_key=lot_key,
                    cutoff_ts=int(cutoff) if cutoff is not None else None,
                    expected_item_count=int(expected_items) if expected_items is not None else None,
                    expected_revision=int(expected) if expected is not None else None,
                    target_fragment_size=int(fragment_size) if fragment_size is not None else None,
                    reference_readings=reference if isinstance(reference, list) else None,
                )
                return HTTPStatus.OK, view.to_dict()

            if method == "POST" and path == "/api/v1/slurry/session/stage":
                payload = self._parse_json(body_bytes)
                lot_key = str(payload.get("lot_key", "")).strip()
                if not lot_key:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_lot_key"}
                if "fragment_index" not in payload:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_fragment_index"}
                readings = payload.get("readings")
                if not isinstance(readings, list):
                    return HTTPStatus.BAD_REQUEST, {"error": "readings_must_be_a_list"}
                expected = payload.get("expected_revision")
                result = service.stage_fragment(
                    lot_key=lot_key,
                    fragment_index=int(payload["fragment_index"]),
                    readings=readings,
                    expected_revision=int(expected) if expected is not None else None,
                )
                return HTTPStatus.OK, result.to_dict()

            if method == "POST" and path == "/api/v1/slurry/session/finalize":
                payload = self._parse_json(body_bytes)
                lot_key = str(payload.get("lot_key", "")).strip()
                if not lot_key:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_lot_key"}
                expected = payload.get("expected_revision")
                mb_size = payload.get("micro_batch_size")
                result = service.finalize(
                    lot_key=lot_key,
                    expected_revision=int(expected) if expected is not None else None,
                    micro_batch_size=int(mb_size) if mb_size is not None else None,
                )
                return HTTPStatus.OK, result.to_dict()

            if method == "GET" and path == "/api/v1/slurry/session/status":
                params = urllib_parse_qs(query)
                lot_keys = params.get("lot_key", [])
                if not lot_keys or not lot_keys[0].strip():
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_lot_key_query_param"}
                view = service.get_session_status(lot_keys[0].strip())
                return HTTPStatus.OK, view.to_dict()
        except (ResumeSessionConflictError, RevisionConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": type(exc).__name__, "detail": str(exc)}
        except IdempotencyMismatchError as exc:
            return HTTPStatus.CONFLICT, {"error": type(exc).__name__, "detail": str(exc)}
        except ResumeSessionStateError as exc:
            return HTTPStatus.CONFLICT, {"error": type(exc).__name__, "detail": str(exc)}
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "session_not_found", "detail": str(exc)}
        except (ValueError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": str(exc)}
        return HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method_not_allowed", "path": path}

    def _dispatch_store_prefix(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
    ) -> tuple[int, dict[str, Any]]:
        """Handle /api/v1/store/* endpoints."""
        if method == "GET" and path == "/api/v1/store/snapshot":
            return HTTPStatus.OK, self._pipeline.snapshot()
        if method == "POST" and path == "/api/v1/store/rollback":
            try:
                payload = self._parse_json(body_bytes)
                if "target_revision" not in payload:
                    return HTTPStatus.BAD_REQUEST, {"error": "missing_target_revision"}
                result = self._pipeline.rollback_rule_revision(int(payload["target_revision"]))
                return HTTPStatus.OK, result
            except UnknownRevisionError as exc:
                return HTTPStatus.NOT_FOUND, {"error": "unknown_revision", "detail": str(exc)}
            except (ValueError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_payload", "detail": str(exc)}
        return HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method_not_allowed", "path": path}

    def _dispatch_audit_prefix(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
    ) -> tuple[int, dict[str, Any]]:
        """Handle /api/v1/audit/* endpoints."""
        if method == "POST" and path == "/api/v1/audit/parity":
            try:
                payload = self._parse_json(body_bytes)
                lot_key = str(payload.get("lot_key", "http-parity-lot"))
                raw_list = payload.get("readings")
                if raw_list:
                    readings = [SlurryReading.from_dict(r, default_lot=lot_key) for r in raw_list]
                else:
                    count = int(payload.get("sample_count", 15))
                    readings = list(build_synthetic_slurry_lot(lot_key=lot_key, count=max(3, count)))
                report = self._auditor.run_six_mode_parity(readings, lot_key=lot_key)
                return HTTPStatus.OK, report.to_dict()
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_audit_payload", "detail": str(exc)}
        if method == "POST" and path == "/api/v1/audit/resume-parity":
            try:
                payload = self._parse_json(body_bytes)
                lot_key = str(payload.get("lot_key", "http-resume-lot"))
                raw_list = payload.get("readings")
                if raw_list:
                    readings = [SlurryReading.from_dict(r, default_lot=lot_key) for r in raw_list]
                else:
                    count = int(payload.get("sample_count", 60))
                    readings = list(build_synthetic_slurry_lot(lot_key=lot_key, count=max(3, count)))
                cutoff = payload.get("cutoff_ts")
                fragment_size = payload.get("target_fragment_size")
                report = self._auditor.run_resume_parity(
                    readings,
                    lot_key=lot_key,
                    cutoff_ts=int(cutoff) if cutoff is not None else None,
                    target_fragment_size=(
                        int(fragment_size) if fragment_size is not None
                        else self._resume_service.planner.target_fragment_size
                    ),
                )
                return HTTPStatus.OK, report.to_dict()
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid_audit_payload", "detail": str(exc)}
        return HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method_not_allowed", "path": path}


class _StearinRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler forwarding all requests into StearinAPIDispatcher."""

    dispatcher: StearinAPIDispatcher

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def _handle(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        status, payload = self.dispatcher.dispatch(method, self.path, body)
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress noisy default stderr access logs during tests and CLI runs."""
        _ = (format, args)


def create_http_server(
    host: str,
    port: int,
    pipeline: PalmStearinPipeline,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to the given host, port, and pipeline."""
    dispatcher = StearinAPIDispatcher(pipeline=pipeline)

    class _BoundHandler(_StearinRequestHandler):
        pass

    _BoundHandler.dispatcher = dispatcher
    return ThreadingHTTPServer((host, port), _BoundHandler)
