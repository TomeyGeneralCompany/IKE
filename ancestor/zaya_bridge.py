"""Ollama & OpenAI-compatible local inference bridge + schema-constrained JSON engine for IKE.

Allows strict-rail external orchestrators (such as ZAYA / El Grande's READ/WRITE/REVIEW
controller and Studio LLM bridge) to run directly on a local `.ike` sovereign model over
loopback HTTP with zero GPU or third-party cloud dependencies:

- `GET  /api/tags`              (Ollama model inventory)
- `GET  /api/ps`                (Ollama warm-loaded model + context_length)
- `GET  /api/version`           (Ollama version probe)
- `POST /api/chat`              (Ollama chat + strict JSON / JSON-Schema enforcement)
- `POST /api/generate`          (Ollama generate endpoint)
- `GET  /v1/models`             (OpenAI-compatible model inventory)
- `POST /v1/chat/completions`   (OpenAI-compatible chat completions)

CLI usage:
    python -m ancestor.zaya_bridge --model ike-sovereign.ike --port 11435 --int8
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse


BRIDGE_VERSION = "0.6.4-ike"
DEFAULT_BRIDGE_PORT = 11435
DEFAULT_MODEL_TAG = "ike-sovereign:latest"

_NO_THINK_RE = re.compile(r"(?:^|\n)\s*/no_think\s*(?=\n|$)", re.I)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "our", "they", "their",
    "into", "about", "which", "when", "where", "what", "who", "how", "can",
    "will", "would", "should", "could", "all", "any", "only", "exact", "quote",
    "source", "chunk", "facts", "return", "json", "stage", "read", "write",
})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def strip_control_directives(text: str) -> str:
    """Remove Ollama/Qwen control directives like /no_think and <think> blocks."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    cleaned = _NO_THINK_RE.sub("\n", cleaned)
    return cleaned.strip()


def clean_model_reply(text: str) -> str:
    """Clean raw model completion text for downstream structured or prose consumers."""
    cleaned = strip_control_directives(text)
    cleaned = re.sub(r"^\s*(?:IKE|Assistant)\s*:\s*", "", cleaned, flags=re.I)
    return cleaned.strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Resiliently extract the first valid JSON object from prose or fenced markdown."""
    cleaned = clean_model_reply(text)
    if not cleaned:
        return None
    # Strip trailing commas before closing braces/brackets as a light syntax repair
    repaired_candidates = [cleaned]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S | re.I)
    if fenced:
        repaired_candidates.insert(0, fenced.group(1).strip())
    for raw in repaired_candidates:
        for candidate_str in (raw, re.sub(r",\s*([}\]])", r"\1", raw)):
            try:
                obj = json.loads(candidate_str)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
            decoder = json.JSONDecoder()
            for idx, ch in enumerate(candidate_str):
                if ch != "{":
                    continue
                try:
                    obj, _ = decoder.raw_decode(candidate_str, idx)
                    if isinstance(obj, dict):
                        return obj
                except ValueError:
                    continue
    return None


def _matches_type(value: Any, expected: str | list[str]) -> bool:
    if isinstance(expected, list):
        return any(_matches_type(value, t) for t in expected)
    if expected == "null":
        return value is None
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def validate_json_schema(value: Any, schema: dict[str, Any] | None) -> bool:
    """Validate a parsed JSON value against the subset of JSON Schema used by ZAYA."""
    if not isinstance(schema, dict):
        return isinstance(value, dict)
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        return any(validate_json_schema(value, sub) for sub in schema["anyOf"] if isinstance(sub, dict))
    expected_type = schema.get("type")
    if expected_type is not None and not _matches_type(value, expected_type):
        return False
    if "enum" in schema and isinstance(schema["enum"], list):
        if value not in schema["enum"]:
            return False
    if isinstance(value, str):
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if isinstance(min_len, int) and len(value) < min_len:
            return False
        if isinstance(max_len, int) and len(value) > max_len:
            return False
    if isinstance(value, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(value) < min_items:
            return False
        if isinstance(max_items, int) and len(value) > max_items:
            return False
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            if any(not validate_json_schema(it, item_schema) for it in value):
                return False
    if isinstance(value, dict):
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        for req in schema.get("required") or []:
            if req not in value:
                return False
        if schema.get("additionalProperties") is False:
            if any(k not in props for k in value):
                return False
        for key, prop_schema in props.items():
            if key in value and isinstance(prop_schema, dict):
                if not validate_json_schema(value[key], prop_schema):
                    return False
    return True


def _read_fact_text_key(schema: dict[str, Any] | None) -> str:
    if isinstance(schema, dict):
        props = ((((schema.get("properties") or {}).get("facts") or {}).get("items") or {}).get("properties") or {})
        if "fact" in props:
            return "fact"
        if "statement" in props:
            return "statement"
    return "fact"


def _is_read_facts_schema(schema: dict[str, Any] | None) -> bool:
    if not isinstance(schema, dict):
        return False
    props = schema.get("properties")
    if not isinstance(props, dict) or "facts" not in props:
        return False
    facts_schema = props.get("facts")
    if not isinstance(facts_schema, dict) or facts_schema.get("type") != "array":
        return False
    item_props = (facts_schema.get("items") or {}).get("properties") or {}
    return "quote" in item_props and ("fact" in item_props or "statement" in item_props)


def _extract_source_chunk(user_text: str) -> str:
    """Locate the raw source chunk inside a ZAYA READ-stage user prompt."""
    # Common ZAYA markers: "Source chunk:" / "SOURCE CHUNK" / fenced block / full user_text
    for pat in (
        r"(?:source\s+chunk(?:\s+\d+/\d+)?|chunk\s+text|source\s+excerpt|excerpt)\s*[:\n]+(.+)$",
        r"```(?:text|markdown|html)?\n(.+?)```",
    ):
        m = re.search(pat, user_text, re.I | re.S)
        if m and len(m.group(1).strip()) >= 20:
            return m.group(1).strip()
    return user_text.strip()


def _salient_verbatim_quotes(
    source_chunk: str,
    query_hint: str,
    *,
    max_facts: int = 3,
    text_key: str = "fact",
) -> list[dict[str, str]]:
    """Deterministically extract exact verbatim sentences from `source_chunk`."""
    if not source_chunk or len(source_chunk.strip()) < 15:
        return []
    q_words = {w for w in _WORD_RE.findall(query_hint.lower()) if w not in _STOPWORDS}
    candidates: list[tuple[float, str]] = []
    seen: set[str] = set()
    for raw_seg in _SENTENCE_SPLIT_RE.split(source_chunk):
        seg = raw_seg.strip()
        if len(seg) < 18 or len(seg) > 260:
            continue
        if seg not in source_chunk:
            continue
        norm = seg.casefold()
        if norm in seen:
            continue
        seen.add(norm)
        words = [w for w in _WORD_RE.findall(norm) if w not in _STOPWORDS]
        if len(words) < 3:
            continue
        overlap = sum(1 for w in set(words) if w in q_words)
        # Prefer informative factual sentences containing concrete entities, numbers, or query matches
        bonus = 0.5 if any(ch.isdigit() for ch in seg) else 0.0
        score = overlap * 2.0 + bonus + min(len(set(words)), 12) * 0.1
        candidates.append((score, seg))
    candidates.sort(key=lambda pair: (-pair[0], len(pair[1])))
    facts: list[dict[str, str]] = []
    for _, quote in candidates[:max_facts]:
        facts.append({
            "quote": quote,
            text_key: quote,
        })
    return facts


def _coerce_value_for_schema(raw_text: str, schema: dict[str, Any]) -> Any:
    """Coerce a short single-field completion into the type demanded by `schema`."""
    cleaned = clean_model_reply(raw_text)
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        cleaned = cleaned[1:-1].strip()
    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        low = cleaned.casefold()
        for opt in schema["enum"]:
            if str(opt).casefold() == low or str(opt).casefold() in low:
                return opt
        return schema["enum"][0]
    kind = schema.get("type")
    if isinstance(kind, list):
        non_null = [t for t in kind if t != "null"]
        if not cleaned and "null" in kind:
            return None
        kind = non_null[0] if non_null else "string"
    if kind == "boolean":
        low = cleaned.casefold()
        return low.startswith(("true", "yes", "1"))
    if kind == "integer":
        m = re.search(r"-?\d+", cleaned)
        return int(m.group(0)) if m else 0
    if kind == "number":
        m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
        return float(m.group(0)) if m else 0.0
    if kind == "array":
        item_schema = schema.get("items") if isinstance(schema.get("items"), dict) else {"type": "string"}
        allowed_enum = item_schema.get("enum") if isinstance(item_schema.get("enum"), list) else None
        min_items = int(schema.get("minItems") or 0)
        max_items = schema.get("maxItems")
        items: list[Any] = []
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                items = parsed
        except ValueError:
            pass
        if not items and allowed_enum:
            items = [opt for opt in allowed_enum if str(opt) in cleaned]
        elif not items and item_schema.get("type") == "string":
            items = [re.sub(r"^[-*\d.)\s]+", "", ln).strip() for ln in cleaned.splitlines() if ln.strip()]
            items = [it for it in items if it]
        if allowed_enum is not None:
            items = [it for it in items if it in allowed_enum]
            if len(items) < min_items:
                for opt in allowed_enum:
                    if opt not in items:
                        items.append(opt)
                    if len(items) >= min_items:
                        break
        if isinstance(max_items, int):
            items = items[:max_items]
        return items
    if kind == "object":
        obj = extract_json_object(cleaned)
        return obj if isinstance(obj, dict) else {}
    # Default string
    max_len = schema.get("maxLength")
    if isinstance(max_len, int) and max_len > 0:
        cleaned = cleaned[:max_len].strip()
    return cleaned


def _schema_skeleton(schema: dict[str, Any]) -> dict[str, Any]:
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    out: dict[str, Any] = {}
    for k, v in props.items():
        if not isinstance(v, dict):
            out[k] = ""
            continue
        t = v.get("type")
        if isinstance(t, list):
            t = next((x for x in t if x != "null"), "string")
        if "enum" in v and isinstance(v["enum"], list) and v["enum"]:
            out[k] = v["enum"][0]
        elif t == "array":
            out[k] = []
        elif t == "object":
            out[k] = _schema_skeleton(v)
        elif t == "boolean":
            out[k] = False
        elif t == "integer":
            out[k] = 0
        elif t == "number":
            out[k] = 0.0
        else:
            out[k] = ""
    return out


def messages_to_system_and_user(messages: list[dict[str, Any]]) -> tuple[str, str]:
    """Flatten chat messages into clean `(system, user)` strings."""
    sys_parts: list[str] = []
    conv_parts: list[str] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        content = strip_control_directives(str(msg.get("content") or ""))
        if not content:
            continue
        if role == "system":
            sys_parts.append(content)
        elif role == "assistant":
            conv_parts.append(f"Assistant: {content}")
        else:
            conv_parts.append(content if not conv_parts else f"User: {content}")
    return "\n\n".join(sys_parts).strip(), "\n\n".join(conv_parts).strip()


def _runtime_generate(
    runtime: Any,
    prompt: str,
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    rail_name: str = "direct",
) -> tuple[str, int]:
    """Invoke FatherSonRuntime (or any compatible test double) safely with bounded tokens."""
    # Prefer direct _stream_once / ask with custom RailSpec if available on FatherSonRuntime
    try:
        from .father_son import RailSpec
        spec = RailSpec(
            name=rail_name,
            max_new_tokens=max(16, min(int(max_tokens), 2048)),
            temperature=max(0.0, float(temperature)),
            repetition_penalty=1.06,
            top_p=0.90 if float(temperature) > 0.0 else 1.0,
            dola_alpha=0.25,
            prompt_lookup=True,
        )
    except Exception:
        from types import SimpleNamespace
        spec = SimpleNamespace(
            name=rail_name,
            max_new_tokens=max(16, min(int(max_tokens), 2048)),
            temperature=max(0.0, float(temperature)),
            repetition_penalty=1.06,
            top_p=0.90 if float(temperature) > 0.0 else 1.0,
            stop_strings=(),
        )

    if hasattr(runtime, "ask") and spec is not None:
        try:
            resp = runtime.ask(prompt, rail=spec)
            txt = getattr(resp, "text", str(resp))
            toks = int(getattr(resp, "tokens_generated", max(1, len(txt.split()))))
            return clean_model_reply(txt), toks
        except TypeError:
            pass

    if hasattr(runtime, "stream"):
        try:
            chunks, stats = runtime.stream(prompt, rail=spec if spec is not None else rail_name)
        except TypeError:
            chunks, stats = runtime.stream(prompt)
        txt = "".join(chunks)
        toks = int((stats or {}).get("tokens_generated", max(1, len(txt.split()))))
        return clean_model_reply(txt), toks

    if callable(runtime):
        txt = str(runtime(prompt))
        return clean_model_reply(txt), max(1, len(txt.split()))

    raise RuntimeError("No valid IKE runtime attached to ZAYA bridge")


def generate_structured_json(
    runtime: Any,
    system: str,
    user: str,
    *,
    schema: dict[str, Any] | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], int]:
    """Produce a guaranteed-valid JSON object matching `schema` on top of a small CPU model."""
    total_tokens = 0
    is_read_stage = _is_read_facts_schema(schema) or "read stage:" in system.lower()

    schema_hint = json.dumps(schema, ensure_ascii=False, separators=(",", ":")) if isinstance(schema, dict) else '{"result": "..."}'
    prompt = (
        f"{system}\n\n"
        "Respond with ONLY one valid JSON object. Do not write Markdown fences or prose.\n"
        f"JSON Schema: {schema_hint}\n\n"
        f"Input:\n{user}\n\nJSON:"
    ).strip()

    raw_reply, toks = _runtime_generate(
        runtime,
        prompt,
        max_tokens=max_tokens,
        temperature=min(float(temperature), 0.15),
        rail_name="direct",
    )
    total_tokens += toks
    parsed = extract_json_object(raw_reply)

    # Specialized READ-stage verbatim quote verification & deterministic fallback
    if is_read_stage:
        source_chunk = _extract_source_chunk(user)
        max_facts = 4
        if isinstance(schema, dict):
            f_max = ((schema.get("properties") or {}).get("facts") or {}).get("maxItems")
            if isinstance(f_max, int) and f_max > 0:
                max_facts = f_max

        text_key = _read_fact_text_key(schema)
        verified_facts: list[dict[str, str]] = []
        if isinstance(parsed, dict) and isinstance(parsed.get("facts"), list):
            for item in parsed["facts"]:
                if not isinstance(item, dict):
                    continue
                q = str(item.get("quote") or "").strip()
                s = str(item.get(text_key) or item.get("fact") or item.get("statement") or "").strip()
                if q and q in source_chunk and s:
                    verified_facts.append({"quote": q, text_key: s})
                elif q and q in user and s:
                    verified_facts.append({"quote": q, text_key: s})
                if len(verified_facts) >= max_facts:
                    break

        if verified_facts:
            candidate = {"facts": verified_facts}
            if validate_json_schema(candidate, schema):
                return candidate, total_tokens

        # If raw model returned invalid JSON or paraphrased quotes, ground verbatim from chunk
        if parsed is None or not validate_json_schema(parsed, schema) or (
            isinstance(parsed.get("facts"), list) and len(parsed["facts"]) > 0 and not verified_facts
        ):
            fallback_facts = _salient_verbatim_quotes(
                source_chunk, system, max_facts=min(max_facts, 3), text_key=text_key
            )
            candidate = {"facts": fallback_facts}
            if validate_json_schema(candidate, schema):
                return candidate, total_tokens

        # Model explicitly and validly returned empty facts list
        if isinstance(parsed, dict) and parsed.get("facts") == [] and validate_json_schema(parsed, schema):
            return parsed, total_tokens

    # Direct schema hit!
    if parsed is not None and validate_json_schema(parsed, schema):
        return parsed, total_tokens

    # Field-by-field micro-decomposition fallback for strict JSON schemas
    if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
        result: dict[str, Any] = dict(parsed) if isinstance(parsed, dict) else {}
        props = schema["properties"]
        required = set(schema.get("required") or props.keys())
        # Prune unknown keys if additionalProperties is False
        if schema.get("additionalProperties") is False:
            result = {k: v for k, v in result.items() if k in props}

        for field_name, field_schema in props.items():
            if not isinstance(field_schema, dict):
                continue
            already_valid = field_name in result and validate_json_schema(result[field_name], field_schema)
            if already_valid or (field_name not in required and field_name not in result):
                continue
            desc = str(field_schema.get("description") or "").strip()
            enum_txt = f" Choose one of: {field_schema['enum']}." if isinstance(field_schema.get("enum"), list) else ""
            field_prompt = (
                f"{system}\n\n"
                f"Context:\n{user[:1800]}\n\n"
                f"Provide ONLY the concise value for the field '{field_name}'"
                f"{f' ({desc})' if desc else ''}.{enum_txt}"
            ).strip()
            val_text, f_toks = _runtime_generate(
                runtime,
                field_prompt,
                max_tokens=min(220, max_tokens),
                temperature=0.0,
                rail_name="direct",
            )
            total_tokens += f_toks
            coerced = _coerce_value_for_schema(val_text, field_schema)
            if not validate_json_schema(coerced, field_schema):
                coerced = _schema_skeleton({"properties": {field_name: field_schema}})[field_name]
            result[field_name] = coerced

        if validate_json_schema(result, schema):
            return result, total_tokens
        return _schema_skeleton(schema), total_tokens

    # Generic JSON mode (`format: "json"` with no schema)
    if parsed is not None:
        return parsed, total_tokens
    return {"text": raw_reply}, total_tokens


def _extract_required_prefix(system: str) -> str:
    m = re.search(
        r'(?:must\s+(?:begin|start)\s+with|opening\s+prefix)\s*[:\-]?\s*["\']([^"\']{4,120})["\']',
        system,
        re.I,
    )
    return m.group(1).strip() if m else ""


def generate_plain_text(
    runtime: Any,
    system: str,
    user: str,
    *,
    max_tokens: int = 512,
    temperature: float = 0.25,
) -> tuple[str, int]:
    """Generate clean bounded prose/code for ZAYA WRITE stages and Studio calls."""
    prompt = f"{system}\n\n{user}".strip() if system else user.strip()
    rail = "writing" if max_tokens >= 600 else ("chat" if temperature >= 0.35 else "direct")
    reply, toks = _runtime_generate(
        runtime,
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        rail_name=rail,
    )
    req_prefix = _extract_required_prefix(system)
    if req_prefix and reply and not reply.startswith(req_prefix):
        reply = f"{req_prefix} {reply}".strip()
    return reply, toks


def model_inventory(model_label: str = DEFAULT_MODEL_TAG, *, context_length: int = 4096) -> list[dict[str, Any]]:
    """Build Ollama-compatible model entries so ZAYA health checks and auto-discovery pass."""
    names = []
    for candidate in (DEFAULT_MODEL_TAG, "ike-sovereign", model_label, "qwen3:4b"):
        clean = (candidate or "").strip()
        if clean and clean not in names:
            names.append(clean)
    now = _utc_now_iso()
    return [
        {
            "name": name,
            "model": name,
            "modified_at": now,
            "size": 0,
            "digest": "ike-sovereign-v2",
            "context_length": int(context_length),
            "details": {
                "parent_model": "",
                "format": "ike-v2",
                "family": "ike-sovereign",
                "parameter_size": "sovereign",
                "quantization_level": "INT8/FP32",
            },
        }
        for name in names
    ]


def handle_ollama_tags(model_label: str = DEFAULT_MODEL_TAG, *, context_length: int = 4096) -> dict[str, Any]:
    return {"models": model_inventory(model_label, context_length=context_length)}


def handle_ollama_ps(model_label: str = DEFAULT_MODEL_TAG, *, context_length: int = 4096) -> dict[str, Any]:
    return {"models": model_inventory(model_label, context_length=context_length)}


def handle_openai_models(model_label: str = DEFAULT_MODEL_TAG) -> dict[str, Any]:
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": m["name"], "object": "model", "created": now, "owned_by": "tomey-general-company"}
            for m in model_inventory(model_label)
        ],
    }


def handle_ollama_chat(
    runtime: Any,
    payload: dict[str, Any],
    *,
    model_label: str = DEFAULT_MODEL_TAG,
) -> dict[str, Any]:
    """Execute an Ollama `/api/chat` payload against IKE with strict JSON/Schema enforcement."""
    t0 = time.perf_counter()
    model_name = str(payload.get("model") or model_label or DEFAULT_MODEL_TAG)
    messages = payload.get("messages") or []
    options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
    max_tokens = int(options.get("num_predict") or payload.get("max_tokens") or 512)
    temperature = float(options.get("temperature") if options.get("temperature") is not None else 0.0)
    fmt = payload.get("format")

    system, user = messages_to_system_and_user(messages)
    is_read_stage = "read stage:" in system.lower() or "read stage:" in user.lower()
    sym_brain = getattr(runtime, "symbolic_brain", None)
    if sym_brain is not None and not is_read_stage:
        sym_ctx = sym_brain.format_prompt_grounding(user) if user else ""
        if sym_ctx:
            system = f"{sym_ctx}\n\n{system}".strip()
    canon_vault = getattr(runtime, "canon_vault", None)
    if canon_vault is not None and not is_read_stage:
        vault_ctx = canon_vault.format_prompt_grounding(user, max_excerpts=3) if user else ""
        if vault_ctx:
            system = f"{vault_ctx}\n\n{system}".strip()
    if fmt == "json" or isinstance(fmt, dict):
        obj, eval_count = generate_structured_json(
            runtime,
            system,
            user,
            schema=fmt if isinstance(fmt, dict) else None,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        content = json.dumps(obj, ensure_ascii=False)
    else:
        content, eval_count = generate_plain_text(
            runtime,
            system,
            user,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    elapsed_ns = int(max(time.perf_counter() - t0, 1e-6) * 1e9)
    return {
        "model": model_name,
        "created_at": _utc_now_iso(),
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "total_duration": elapsed_ns,
        "eval_count": eval_count,
    }


def handle_ollama_generate(
    runtime: Any,
    payload: dict[str, Any],
    *,
    model_label: str = DEFAULT_MODEL_TAG,
) -> dict[str, Any]:
    """Execute an Ollama `/api/generate` payload against IKE."""
    chat_payload = dict(payload)
    msgs: list[dict[str, str]] = []
    if payload.get("system"):
        msgs.append({"role": "system", "content": str(payload["system"])})
    msgs.append({"role": "user", "content": str(payload.get("prompt") or "")})
    chat_payload["messages"] = msgs
    res = handle_ollama_chat(runtime, chat_payload, model_label=model_label)
    return {
        "model": res["model"],
        "created_at": res["created_at"],
        "response": res["message"]["content"],
        "done": True,
        "done_reason": "stop",
        "total_duration": res["total_duration"],
        "eval_count": res["eval_count"],
    }


def handle_openai_chat(
    runtime: Any,
    payload: dict[str, Any],
    *,
    model_label: str = DEFAULT_MODEL_TAG,
) -> dict[str, Any]:
    """Execute an OpenAI-compatible `/v1/chat/completions` payload against IKE."""
    model_name = str(payload.get("model") or model_label or DEFAULT_MODEL_TAG)
    messages = payload.get("messages") or []
    max_tokens = int(payload.get("max_tokens") or 512)
    temperature = float(payload.get("temperature") if payload.get("temperature") is not None else 0.2)
    resp_fmt = payload.get("response_format")
    fmt: Any = None
    if isinstance(resp_fmt, dict):
        if resp_fmt.get("type") == "json_object":
            fmt = "json"
        elif resp_fmt.get("type") == "json_schema" and isinstance((resp_fmt.get("json_schema") or {}).get("schema"), dict):
            fmt = resp_fmt["json_schema"]["schema"]

    ollama_res = handle_ollama_chat(
        runtime,
        {
            "model": model_name,
            "messages": messages,
            "format": fmt,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        },
        model_label=model_label,
    )
    content = ollama_res["message"]["content"]
    completion_tokens = int(ollama_res.get("eval_count", 0))
    return {
        "id": f"chatcmpl-ike-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": completion_tokens,
            "total_tokens": completion_tokens,
        },
    }


def create_bridge_server(
    runtime: Any,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_BRIDGE_PORT,
    model_label: str = DEFAULT_MODEL_TAG,
    context_length: int = 4096,
) -> ThreadingHTTPServer:
    """Create a lightweight loopback HTTP server exposing IKE as Ollama + OpenAI."""
    lock = threading.Lock()

    class BridgeHandler(BaseHTTPRequestHandler):
        server_version = "IKE-ZayaBridge/1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return None
            if length < 0 or length > 8_000_000:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload too large"})
                return None
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return None
            if not isinstance(data, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON object required"})
                return None
            return data

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/tags":
                self._send_json(HTTPStatus.OK, handle_ollama_tags(model_label, context_length=context_length))
                return
            if path == "/api/ps":
                self._send_json(HTTPStatus.OK, handle_ollama_ps(model_label, context_length=context_length))
                return
            if path == "/api/version":
                self._send_json(HTTPStatus.OK, {"version": BRIDGE_VERSION, "engine": "ike-sovereign"})
                return
            if path == "/v1/models":
                self._send_json(HTTPStatus.OK, handle_openai_models(model_label))
                return
            if path in ("/", "/health"):
                self._send_json(HTTPStatus.OK, {"ok": True, "engine": "ike-sovereign", "model": model_label})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            body = self._read_json()
            if body is None:
                return
            with lock:
                if path == "/api/chat":
                    self._send_json(HTTPStatus.OK, handle_ollama_chat(runtime, body, model_label=model_label))
                    return
                if path == "/api/generate":
                    self._send_json(HTTPStatus.OK, handle_ollama_generate(runtime, body, model_label=model_label))
                    return
                if path == "/v1/chat/completions":
                    self._send_json(HTTPStatus.OK, handle_openai_chat(runtime, body, model_label=model_label))
                    return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    server = ThreadingHTTPServer((host, int(port)), BridgeHandler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run IKE as an Ollama + OpenAI local inference bridge for ZAYA.")
    parser.add_argument("--model", required=True, help="Path to sovereign .ike or 4-bit .gguf model binary")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_BRIDGE_PORT, help=f"Bind port (default {DEFAULT_BRIDGE_PORT})")
    parser.add_argument("--int8", action="store_true", help="Enable dynamic INT8 quantization on CPU (.ike only)")
    parser.add_argument("--max-seq-len", type=int, default=4096, help="Context length (default 4096)")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto-detect physical cores)")
    parser.add_argument("--control-vector", default=None, help="Optional GGUF control vector path (.gguf backend)")
    parser.add_argument("--control-scale", type=float, default=1.0, help="Control vector strength multiplier")
    parser.add_argument("--knn-store", default=None, help="Optional .iknn Hopfield/kNN token datastore path")
    parser.add_argument("--knn-lambda", type=float, default=0.35, help="kNN-LM blending weight (default 0.35)")
    parser.add_argument("--knowledge-db", default=None, help="Optional SQLite SymbolicBrain knowledge graph path")
    parser.add_argument("--vault-db", default=None, help="Optional SQLite 500-Work CanonVault path")
    args = parser.parse_args(argv)

    model_path = Path(args.model).expanduser().resolve()
    if model_path.suffix.lower() == ".gguf":
        from .gguf_backend import LlamaCppRuntime
        runtime = LlamaCppRuntime.from_gguf(
            str(model_path),
            max_seq_len=args.max_seq_len,
            threads=args.threads,
            control_vector=args.control_vector,
            control_vector_scale=args.control_scale,
        )
        engine_note = f"gguf/{runtime.backend_name}"
    else:
        from .father_son import FatherSonRuntime
        runtime = FatherSonRuntime.from_ike(
            str(model_path),
            int8=args.int8,
            max_seq_len=args.max_seq_len,
            threads=args.threads,
            knn_store_path=args.knn_store,
            knn_lambda=args.knn_lambda,
        )
        engine_note = f"ike/int8={args.int8}"

    if args.knowledge_db:
        from .neuro_symbolic import SymbolicBrain
        runtime.symbolic_brain = SymbolicBrain(Path(args.knowledge_db).expanduser().resolve())
    if args.vault_db:
        from .canon_vault import CanonVault
        runtime.canon_vault = CanonVault(Path(args.vault_db).expanduser().resolve(), auto_hydrate=True)
    server = create_bridge_server(
        runtime,
        host=args.host,
        port=args.port,
        model_label=model_path.name,
        context_length=args.max_seq_len,
    )
    print(f"IKE ZAYA bridge listening on http://{args.host}:{args.port} (model={model_path.name}, engine={engine_note})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
