"""Resilient OpenAI / LiteLLM Prompt Enhancer wrapper for MAGI-2 (T2V & I2V).

Uses SandAI-org/MAGI-2's official `t2v.md` / `i2v.md` templates, JSON schemas, and
`pe_markdown.render_markdown`, with automatic fallback for OpenAI-compatible gateways
(such as LiteLLM) when a backend rejects strict `json_schema` or wraps output in fences.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import warnings
from pathlib import Path
from typing import Any, Optional

from PIL import Image

DEFAULT_LITELLM_BASE_URL = "http://localhost:4000/v1"
DEFAULT_LITELLM_MODEL = "deepseek-v4.1-flash"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MAX_TOKENS = 16384

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_ENHANCED_MD_PREFIXES = ("# global_layer", "# global_caption")


def is_already_enhanced_markdown(prompt: str) -> bool:
    """Return True if `prompt` is already rendered MAGI-2 enhancer Markdown."""
    s = prompt.lstrip()
    return any(s.startswith(p) for p in _ENHANCED_MD_PREFIXES)


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output, tolerating markdown code fences or prose padding."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty PE response content")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    m = _FENCE_RE.search(text)
    if m:
        obj = json.loads(m.group(1))
        if isinstance(obj, dict):
            return obj

    # Fallback: outermost balanced {...} slice
    lo = text.find("{")
    hi = text.rfind("}")
    if lo != -1 and hi > lo:
        obj = json.loads(text[lo : hi + 1])
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not extract JSON object from PE response: {text[:400]!r}")


def _validate_pe_dict(obj: dict[str, Any], required_keys: tuple[str, ...], task_name: str) -> dict[str, Any]:
    missing = [k for k in required_keys if k not in obj]
    if missing:
        raise ValueError(f"{task_name} PE JSON missing required top-level keys {missing}")
    return obj


def resolve_pe_config(
    *,
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    reasoning_effort: str = "",
) -> tuple[str, str, str, str]:
    """Resolve (api_key, base_url, model, reasoning_effort) from CLI args -> env vars -> LiteLLM defaults."""
    key = (api_key or os.environ.get("MAGI2_PE_API_KEY", "")).strip()
    url = (base_url or os.environ.get("MAGI2_PE_BASE_URL", "") or DEFAULT_LITELLM_BASE_URL).strip()
    mdl = (model or os.environ.get("MAGI2_PE_MODEL", "") or DEFAULT_LITELLM_MODEL).strip()
    eff = (reasoning_effort or os.environ.get("MAGI2_PE_REASONING_EFFORT", "") or DEFAULT_REASONING_EFFORT).strip()
    return key, url, mdl, eff


class ResilientPromptEnhancer:
    """MAGI-2 T2V/I2V prompt enhancer targeting LiteLLM / OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_LITELLM_BASE_URL,
        model: str = DEFAULT_LITELLM_MODEL,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        max_output_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        import openai

        self.base_url = base_url
        self.model = model
        self.reasoning_effort = reasoning_effort.strip()
        self.max_output_tokens = int(max_output_tokens)
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=float(timeout))

    def _call_chat(
        self,
        user_content: list[dict[str, Any]],
        response_format: Optional[dict[str, Any]],
        *,
        include_effort: bool = True,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": user_content}],
            "max_tokens": self.max_output_tokens,
            "stream": True,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if include_effort and self.reasoning_effort and self.reasoning_effort.lower() != "default":
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        try:
            stream = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            # If the backend rejects `reasoning_effort`, retry once without it
            if "extra_body" in kwargs and ("reasoning_effort" in str(exc) or "extra_body" in str(exc)):
                kwargs.pop("extra_body", None)
                stream = self.client.chat.completions.create(**kwargs)
            else:
                raise
        chunks: list[str] = []
        for ev in stream:
            if not ev.choices:
                continue
            delta = ev.choices[0].delta
            if delta and delta.content:
                chunks.append(delta.content)
        return "".join(chunks)

    def enhance(self, prompt: str, image: Optional[str | Image.Image] = None) -> str:
        from inference.prompt_enhancement.enhancer import I2V_TASK, T2V_TASK, to_image_url  # type: ignore
        from inference.prompt_enhancement.pe_markdown import render_markdown  # type: ignore

        task = I2V_TASK if image is not None else T2V_TASK
        pe_prompt = (
            task.template_path.read_text(encoding="utf-8")
            .replace("{user_input_text}", prompt)
            .replace("{variation_seed}", "")
        )

        user_content: list[dict[str, Any]] = [{"type": "text", "text": pe_prompt}]
        if image is not None:
            user_content.append({"type": "image_url", "image_url": {"url": to_image_url(image)}})

        strict_fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": task.response_schema_name,
                "schema": task.response_schema,
                "strict": True,
            },
        }

        strict_err: Optional[Exception] = None
        try:
            raw = self._call_chat(user_content, strict_fmt)
            pe_dict = _validate_pe_dict(extract_json_object(raw), task.required_top_level_keys, task.name)
            return render_markdown(pe_dict)
        except Exception as exc:
            strict_err = exc
            warnings.warn(
                f"Strict json_schema PE failed on model={self.model!r} ({type(exc).__name__}: {exc}); "
                "retrying with json_object fallback."
            )

        # Fallback: json_object + explicit required top-level schema keys reminder
        fb_suffix = (
            "\n\nIMPORTANT: Return ONLY a valid JSON object matching the schema above, "
            f"containing all required top-level keys: {list(task.required_top_level_keys)}."
        )
        fb_content = list(user_content)
        fb_content[0] = {"type": "text", "text": pe_prompt + fb_suffix}
        try:
            raw = self._call_chat(fb_content, {"type": "json_object"})
            pe_dict = _validate_pe_dict(extract_json_object(raw), task.required_top_level_keys, task.name)
            return render_markdown(pe_dict)
        except Exception as fb_exc:
            raise RuntimeError(
                f"Prompt enhancement failed for model={self.model!r} at {self.base_url} "
                f"(strict: {strict_err}; fallback: {fb_exc})"
            ) from fb_exc


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone MAGI-2 Prompt Enhancer CLI (OpenAI/LiteLLM)")
    ap.add_argument("--magi2-dir", default=os.environ.get("MAGI2_DIR", "./MAGI-2"))
    ap.add_argument("--prompt", default="")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--reasoning-effort", default="", help="none, low (default), medium, high, or default")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--output", default="", help="Optional path to save rendered Markdown")
    args = ap.parse_args()

    import sys

    magi2_s = str(Path(args.magi2_dir).expanduser().resolve())
    if magi2_s not in sys.path:
        sys.path.insert(0, magi2_s)

    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip() if args.prompt_file else args.prompt.strip()
    if not prompt:
        raise SystemExit("Provide --prompt or --prompt-file")

    key, url, mdl, eff = resolve_pe_config(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
    )
    if not key:
        raise SystemExit("Set MAGI2_PE_API_KEY or pass --api-key")

    t0 = time.time()
    pe = ResilientPromptEnhancer(
        api_key=key, base_url=url, model=mdl, reasoning_effort=eff, timeout=args.timeout
    )
    md = pe.enhance(prompt, image=args.image or None)
    print(f"[magi2-pe] model={mdl} effort={eff} | {time.time() - t0:.1f}s | {len(md)} chars", flush=True)
    if args.output:
        Path(args.output).write_text(md, encoding="utf-8")
        print(f"[magi2-pe] Saved -> {args.output}", flush=True)
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
