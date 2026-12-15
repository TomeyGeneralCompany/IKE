"""Swappable, network-sovereign local inference backends for Ancestor.

Proprietary implementation for Tomey General Company, LLC.
All inference backends enforce local-only execution (loopback or private LAN)
so no owner manuscripts, code, business records, or trading data ever leave
owner-controlled hardware.

Backends are cleanly interchangeable behind InferenceBackend so any local
language engine (Ollama/Qwen3, llama.cpp server, or Ancestor's own native
PyTorch weights) can be swapped without modifying governance, retrieval,
verification gates, or Personal Hub modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import time
from typing import Callable, Protocol, runtime_checkable
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


class BackendError(RuntimeError):
    """Non-recoverable inference backend error."""


class TransientBackendError(BackendError):
    """Temporary local inference error safe to retry with checkpoint retention."""


class NetworkSovereigntyError(BackendError):
    """Raised if a configured endpoint attempts to reach a public/external host."""


def strip_thinking_blocks(text: str) -> str:
    """Remove internal reasoning tags (e.g. <think>...</think>) from model output."""
    cleaned = THINK_BLOCK_RE.sub("", text or "")
    cleaned = UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def assert_sovereign_endpoint(url: str, *, allow_private_lan: bool = True) -> str:
    """Verify an HTTP endpoint resolves strictly to loopback or owner private LAN.

    Blocks external/cloud hosts so local sovereignty cannot be silently bypassed.
    """
    parsed = urllib_parse.urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"}:
        raise NetworkSovereigntyError(f"Unsupported endpoint scheme: {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise NetworkSovereigntyError("Endpoint hostname is required")
    if host.lower() == "localhost":
        return url.rstrip("/")
    try:
        addr = ipaddress.ip_address(host.split("%", 1)[0])
        addresses = [addr]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 80, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise NetworkSovereigntyError(
                f"Cannot verify local/private sovereignty of host {host!r}: {exc}"
            ) from exc
        addresses = []
        for info in infos:
            ip_text = info[4][0].split("%", 1)[0]
            addresses.append(ipaddress.ip_address(ip_text))
        if not addresses:
            raise NetworkSovereigntyError(f"Host {host!r} resolved to no addresses")

    for addr in addresses:
        if addr.is_loopback:
            continue
        if allow_private_lan and addr.is_private and not addr.is_multicast and not addr.is_reserved:
            continue
        raise NetworkSovereigntyError(
            f"Refusing non-sovereign external endpoint {url!r} (resolved {addr}). "
            "Ancestor allows loopback or private LAN inference only."
        )
    return url.rstrip("/")


@dataclass(frozen=True)
class GenerationRequest:
    system_prompt: str
    user_prompt: str
    max_tokens: int = 768
    temperature: float = 0.2
    num_ctx: int = 4096
    stop: tuple[str, ...] = ()
    json_mode: bool = False


@dataclass(frozen=True)
class GenerationResult:
    text: str
    raw_text: str
    backend: str
    model: str
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BackendHealth:
    ok: bool
    backend: str
    model: str
    endpoint: str
    detail: str = ""
    sovereign_local: bool = True


@runtime_checkable
class InferenceBackend(Protocol):
    name: str
    model_id: str

    def health(self) -> BackendHealth: ...

    def generate(self, request: GenerationRequest) -> GenerationResult: ...


class OllamaBackend:
    """Local-only Ollama inference backend (e.g., Apache-2.0 qwen3:4b on CPU)."""

    name = "ollama"

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 180.0,
        allow_private_lan: bool = True,
        disable_thinking: bool = True,
    ):
        self.model_id = (model or os.getenv("ANCESTOR_OLLAMA_MODEL", "qwen3:4b")).strip()
        if not self.model_id:
            raise ValueError("Ollama model name cannot be empty")
        raw_url = base_url or os.getenv("ANCESTOR_OLLAMA_URL", "http://127.0.0.1:11434")
        self.base_url = assert_sovereign_endpoint(raw_url, allow_private_lan=allow_private_lan)
        self.timeout_seconds = float(timeout_seconds)
        self.disable_thinking = bool(disable_thinking)

    def _http_json(self, path: str, payload: dict | None = None) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib_request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            if exc.code >= 500 or exc.code == 429:
                raise TransientBackendError(f"Ollama HTTP {exc.code}: {body}") from exc
            raise BackendError(f"Ollama HTTP {exc.code}: {body}") from exc
        except (urllib_error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            raise TransientBackendError(f"Local Ollama unreachable at {self.base_url}: {exc}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TransientBackendError(f"Invalid JSON from local Ollama: {exc}") from exc

    def health(self) -> BackendHealth:
        try:
            data = self._http_json("/api/tags")
            models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
            installed = any(
                m == self.model_id or m.split(":", 1)[0] == self.model_id
                for m in models
            )
            detail = (
                f"model {self.model_id} ready"
                if installed
                else f"model {self.model_id} not pulled (installed: {', '.join(models[:6]) or 'none'})"
            )
            return BackendHealth(
                ok=installed,
                backend=self.name,
                model=self.model_id,
                endpoint=self.base_url,
                detail=detail,
                sovereign_local=True,
            )
        except BackendError as exc:
            return BackendHealth(
                ok=False,
                backend=self.name,
                model=self.model_id,
                endpoint=self.base_url,
                detail=str(exc),
                sovereign_local=True,
            )

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = time.monotonic()
        options: dict = {
            "temperature": max(0.0, float(request.temperature)),
            "num_predict": max(1, int(request.max_tokens)),
            "num_ctx": max(512, int(request.num_ctx)),
        }
        if request.stop:
            options["stop"] = list(request.stop)
        payload: dict = {
            "model": self.model_id,
            "stream": False,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "options": options,
        }
        if self.disable_thinking:
            payload["think"] = False
        if request.json_mode:
            payload["format"] = "json"
        data = self._http_json("/api/chat", payload)
        message = data.get("message") or {}
        raw_text = str(message.get("content", ""))
        cleaned = strip_thinking_blocks(raw_text)
        latency_ms = int((time.monotonic() - started) * 1000)
        return GenerationResult(
            text=cleaned,
            raw_text=raw_text,
            backend=self.name,
            model=str(data.get("model", self.model_id)),
            latency_ms=latency_ms,
            prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(data.get("eval_count", 0) or 0),
            metadata={"done_reason": data.get("done_reason", "")},
        )


class LlamaCppServerBackend:
    """Local-only llama.cpp server (OpenAI-compatible loopback API) backend.

    Enables zero-Ollama sovereign GGUF execution on CPU (llama-server).
    """

    name = "llamacpp"

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 180.0,
        allow_private_lan: bool = True,
    ):
        self.model_id = (model or os.getenv("ANCESTOR_LLAMACPP_MODEL", "local-gguf")).strip()
        raw_url = base_url or os.getenv("ANCESTOR_LLAMACPP_URL", "http://127.0.0.1:8080")
        self.base_url = assert_sovereign_endpoint(raw_url, allow_private_lan=allow_private_lan)
        self.timeout_seconds = float(timeout_seconds)

    def health(self) -> BackendHealth:
        req = urllib_request.Request(f"{self.base_url}/health", method="GET")
        try:
            with urllib_request.urlopen(req, timeout=min(10.0, self.timeout_seconds)) as resp:
                ok = 200 <= resp.status < 300
                body = resp.read().decode("utf-8", errors="replace")[:200]
                return BackendHealth(
                    ok=ok,
                    backend=self.name,
                    model=self.model_id,
                    endpoint=self.base_url,
                    detail=body or "ready",
                    sovereign_local=True,
                )
        except Exception as exc:
            return BackendHealth(
                ok=False,
                backend=self.name,
                model=self.model_id,
                endpoint=self.base_url,
                detail=str(exc),
                sovereign_local=True,
            )

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = time.monotonic()
        payload: dict = {
            "model": self.model_id,
            "temperature": max(0.0, float(request.temperature)),
            "max_tokens": max(1, int(request.max_tokens)),
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }
        if request.stop:
            payload["stop"] = list(request.stop)
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        req = urllib_request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib_error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            if exc.code >= 500 or exc.code == 429:
                raise TransientBackendError(f"llama.cpp HTTP {exc.code}: {body}") from exc
            raise BackendError(f"llama.cpp HTTP {exc.code}: {body}") from exc
        except (urllib_error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            raise TransientBackendError(f"Local llama.cpp server unreachable at {self.base_url}: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise BackendError("llama.cpp server returned no choices")
        raw_text = str((choices[0].get("message") or {}).get("content", ""))
        cleaned = strip_thinking_blocks(raw_text)
        usage = data.get("usage") or {}
        return GenerationResult(
            text=cleaned,
            raw_text=raw_text,
            backend=self.name,
            model=str(data.get("model", self.model_id)),
            latency_ms=int((time.monotonic() - started) * 1000),
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        )


class AncestorNativeBackend:
    """Direct wrapper around Ancestor's own from-scratch PyTorch neural weights.

    Verifies checkpoint SHA-256, tokenizer digest, and constitution digest on load.
    Torch is imported lazily so the rest of the Hub runs with zero PyTorch dependency.
    """

    name = "native"

    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        governance_path: str | Path,
        device: str = "cpu",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.governance_path = Path(governance_path)
        self.device = device
        self.model_id = f"ancestor-native:{self.checkpoint_path.name}"
        self._loaded = None

    def _ensure_loaded(self):
        if self._loaded is not None:
            return self._loaded
        try:
            import torch
        except ImportError as exc:
            raise BackendError("PyTorch is required to run AncestorNativeBackend") from exc
        from .checkpoints import _hash
        from .governance import Constitution
        from .model import AncestorModel, ModelConfig
        from .tokenizer import ByteBPE

        meta_path = self.checkpoint_path.with_suffix(".json")
        if not self.checkpoint_path.is_file() or not meta_path.is_file():
            raise BackendError(f"Missing verified native checkpoint or sidecar: {self.checkpoint_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if _hash(self.checkpoint_path) != meta.get("sha256"):
            raise BackendError("Native checkpoint SHA-256 verification failed")
        tokenizer = ByteBPE.load(self.tokenizer_path)
        constitution = Constitution.load(self.governance_path)
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if state["tokenizer_hash"] != tokenizer.digest():
            raise BackendError("Native checkpoint tokenizer hash mismatch")
        if state["constitution_hash"] != constitution.digest():
            raise BackendError("Native checkpoint constitution hash mismatch")
        dev = torch.device(self.device)
        model = AncestorModel(ModelConfig(**state["model_config"])).to(dev)
        model.load_state_dict(state["model_state"], strict=True)
        model.eval()
        self._loaded = (torch, dev, model, tokenizer, constitution)
        return self._loaded

    def health(self) -> BackendHealth:
        try:
            self._ensure_loaded()
            return BackendHealth(
                ok=True,
                backend=self.name,
                model=self.model_id,
                endpoint=str(self.checkpoint_path),
                detail="verified native PyTorch checkpoint loaded",
                sovereign_local=True,
            )
        except Exception as exc:
            return BackendHealth(
                ok=False,
                backend=self.name,
                model=self.model_id,
                endpoint=str(self.checkpoint_path),
                detail=str(exc),
                sovereign_local=True,
            )

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = time.monotonic()
        torch, dev, model, tokenizer, constitution = self._ensure_loaded()
        from .diagnostics import _decode_with_repetition_guard

        ids = tokenizer.encode_structured([
            ("<|AXIOM|>", constitution.axiom_prefix()),
            ("<|CONTEXT|>", request.system_prompt[:1200]),
            ("<|DERIVE|>", request.user_prompt[:1200] + "\n"),
        ])
        max_ctx = model.cfg.context_length
        if len(ids) >= max_ctx:
            ids = ids[-(max_ctx - 32):]
        end_id = tokenizer.special_id("<|END|>")
        with torch.inference_mode():
            gen_ids = _decode_with_repetition_guard(
                model,
                ids,
                dev=dev,
                end_id=end_id,
                base_vocab=tokenizer.base_vocab_size,
                max_tokens=min(request.max_tokens, 256),
            )
        text = tokenizer.decode(gen_ids, errors="replace") if gen_ids else ""
        return GenerationResult(
            text=text.strip(),
            raw_text=text,
            backend=self.name,
            model=self.model_id,
            latency_ms=int((time.monotonic() - started) * 1000),
            prompt_tokens=len(ids),
            completion_tokens=len(gen_ids),
        )


class ScriptedBackend:
    """Deterministic local backend for repeatable testing and gate verification."""

    name = "scripted"

    def __init__(
        self,
        responder: Callable[[GenerationRequest, int], str] | list[str],
        *,
        model_id: str = "scripted-test-model",
    ):
        self.model_id = model_id
        self._responder = responder
        self.calls: list[GenerationRequest] = []

    def health(self) -> BackendHealth:
        return BackendHealth(
            ok=True,
            backend=self.name,
            model=self.model_id,
            endpoint="in-memory://scripted",
            detail="deterministic test backend ready",
            sovereign_local=True,
        )

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = time.monotonic()
        idx = len(self.calls)
        self.calls.append(request)
        if callable(self._responder):
            raw_text = str(self._responder(request, idx))
        else:
            if not self._responder:
                raise BackendError("ScriptedBackend has no configured responses")
            raw_text = str(self._responder[min(idx, len(self._responder) - 1)])
        cleaned = strip_thinking_blocks(raw_text)
        return GenerationResult(
            text=cleaned,
            raw_text=raw_text,
            backend=self.name,
            model=self.model_id,
            latency_ms=int((time.monotonic() - started) * 1000),
            prompt_tokens=max(1, len(request.system_prompt + request.user_prompt) // 4),
            completion_tokens=max(1, len(cleaned) // 4),
        )


def create_backend(
    kind: str | None = None,
    *,
    model: str | None = None,
    base_url: str | None = None,
    checkpoint_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    governance_path: str | Path | None = None,
    timeout_seconds: float = 180.0,
) -> InferenceBackend:
    """Construct an inference backend by name so engines are swappable via config."""
    selected = (kind or os.getenv("ANCESTOR_BACKEND", "ollama")).strip().lower()
    if selected == "ollama":
        return OllamaBackend(model=model, base_url=base_url, timeout_seconds=timeout_seconds)
    if selected in {"llamacpp", "llama.cpp", "llama-server"}:
        return LlamaCppServerBackend(model=model, base_url=base_url, timeout_seconds=timeout_seconds)
    if selected in {"native", "ancestor_native"}:
        if not (checkpoint_path and tokenizer_path and governance_path):
            raise ValueError("native backend requires checkpoint_path, tokenizer_path, and governance_path")
        return AncestorNativeBackend(
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            governance_path=governance_path,
        )
    raise ValueError(f"Unknown backend kind: {selected!r} (expected ollama, llamacpp, or native)")
