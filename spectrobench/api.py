"""Unified, checkpointed, resumable API & CLI client for SpectroBench.

Zero hardcoded API keys: reads from environment variables:
  KEY_CLAUDE, KEY_GPT, KEY_GPT_FALLBACK, KEY_GEMINI, KEY_GEMINI_FALLBACK, KEY_CN
Features:
  - Streaming on OpenAI / Anthropic endpoints to prevent 180s Cloudflare 524 timeouts
  - Verified Gemini v1beta direct thinking channel (includeThoughts=True, maxOutputTokens=32768)
  - Official Claude Code CLI isolation (--allowedTools Read for image; --tools "" for text-only)
  - Exact logging of model_version, thinking/reasoning tokens, elapsed_s, attempts, cost
  - Infinite-safe backoff retry on gateway/network errors (never counts timeout as model error)
"""
import base64
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import requests

_TLS = threading.local()


def get_session():
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        _TLS.session = s
    return s


def reset_session():
    s = getattr(_TLS, "session", None)
    if s is not None:
        try:
            s.close()
        except Exception:
            pass
        _TLS.session = None

# Endpoints default to the official APIs. Set these variables to route requests through another compatible endpoint.
BASE_OAI = os.environ.get("SPECTROBENCH_OPENAI_URL", "https://api.openai.com/v1/chat/completions")
BASE_ANTH = os.environ.get("SPECTROBENCH_ANTHROPIC_URL", "https://api.anthropic.com/v1/messages")
BASE_GEM = os.environ.get("SPECTROBENCH_GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/models")


def get_keys():
    return {
        "claude": os.environ.get("KEY_CLAUDE", ""),
        "gpt": os.environ.get("KEY_GPT", ""),
        "gpt_fb": os.environ.get("KEY_GPT_FALLBACK", ""),
        "gemini": os.environ.get("KEY_GEMINI", ""),
        "gemini_fb": os.environ.get("KEY_GEMINI_FALLBACK", ""),
        "cn": os.environ.get("KEY_CN", ""),
    }


MODEL_CONFIGS = {
    "claude-opus-5-5": {
        "backend": "claude_cli",
        "model": "claude-opus-5-5",
        "effort": "high",
        "max_workers": 4,
        "timeout": 360,
    },
    "gpt-6.2-astra": {
        "backend": "openai_stream",
        "key_name": "gpt",
        "fb_key_name": "gpt_fb",
        "model": "gpt-6.2-astra",
        "reasoning_effort": "medium",
        "draw_reasoning_effort": "high",
        "max_tokens": 16384,
        "max_workers": 4,
        "timeout": 220,
    },
    "gemini-4-neon": {
        "backend": "gemini_v1beta",
        "key_name": "gemini",
        "fb_key_name": "gemini_fb",
        "model": "gemini-4-neon",
        "thinking_level": "MEDIUM",
        "draw_thinking_level": "HIGH",
        "max_tokens": 32768,
        "max_workers": 6,
        "timeout": 300,
    },
    "gemini-4-carbon": {
        "backend": "gemini_v1beta",
        "key_name": "gemini",
        "fb_key_name": "gemini_fb",
        "model": "gemini-4-carbon",
        "thinking_level": "MEDIUM",
        "draw_thinking_level": "HIGH",
        "max_tokens": 32768,
        "max_workers": 6,
        "timeout": 300,
    },
    "deepseek-v4-vision": {
        "backend": "openai_stream",
        "key_name": "cn",
        "model": "deepseek-v4-flash-vision-exp",
        "reasoning_effort": "low",
        "draw_reasoning_effort": "low",
        "max_tokens": 24576,
        "max_workers": 4,
        "timeout": 300,
    },
    "minimax-m3": {
        "backend": "anthropic_stream",
        "key_name": "cn",
        "model": "MiniMax-M3",
        "thinking_budget": 4096,
        "draw_thinking_budget": 6144,
        "max_tokens": 24576,
        "max_workers": 4,
        "timeout": 300,
    },
}


def extract_final_answer(text, task_type="open_word"):
    """Extract structured FINAL_ANSWER; returns (answer_str, valid_format_bool)."""
    if not text:
        return "", False
    # Check FINAL_ANSWER: line first
    matches = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", text, flags=re.I)
    if matches:
        raw = matches[-1].strip().strip("`*\"'<>[](). ")
    else:
        # No explicit tag -> mark format invalid unless drawing code task
        if task_type == "draw_code":
            code = extract_python_code(text)
            return code, bool(code)
        return "", False

    if task_type == "mc4":
        m = re.search(r"\b([ABCD])\b", raw.upper())
        return (m.group(1), True) if m else (raw, False)
    if task_type == "mc10":
        m = re.search(r"\b([ABCDEFGHIJ])\b", raw.upper())
        return (m.group(1), True) if m else (raw, False)
    if task_type == "tones4":
        digs = re.findall(r"[1234]", raw)
        if len(digs) >= 4:
            return ",".join(digs[:4]), True
        return raw, False
    if task_type == "melody_seq":
        # Preserve lowercase 'b' for flats (e.g. Bb4, Eb5) before uppercasing!
        notes = re.findall(r"(?<![A-Za-z])([A-Ga-g][#b]?[0-9])(?![A-Za-z0-9])", raw)
        if notes:
            norm_notes = [n[0].upper() + (n[1] if len(n) == 3 else "") + n[-1] for n in notes]
            return " ".join(norm_notes), True
        return raw, False
    if task_type in ("open_word", "open_phrase"):
        clean = re.sub(r"[^a-zA-Z0-9 '\-]", " ", raw).strip().lower()
        clean = re.sub(r"\s+", " ", clean)
        return (clean, True) if clean else ("", False)
    return raw, bool(raw)


def extract_python_code(text):
    if not text:
        return ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        # Prefer block containing def paint_spectrogram
        for b in reversed(blocks):
            if "def paint_spectrogram" in b:
                return b.strip()
        return blocks[-1].strip()
    if "def paint_spectrogram" in text:
        idx = text.index("def paint_spectrogram")
        # Include leading imports if present
        pre = text[:idx]
        imp_lines = [ln for ln in pre.splitlines() if ln.strip().startswith(("import ", "from "))]
        return ("\n".join(imp_lines) + "\n\n" + text[idx:]).strip()
    return ""


def _b64_png(png_path):
    with open(png_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def call_claude_cli(cfg, prompt, png_path=None, is_draw=False, max_retries=3):
    keys = get_keys()
    env = dict(os.environ)
    if os.environ.get("SPECTROBENCH_CLAUDE_CLI_BASE_URL"):
        env["ANTHROPIC_BASE_URL"] = os.environ["SPECTROBENCH_CLAUDE_CLI_BASE_URL"]
    if keys["claude"]:
        env["ANTHROPIC_AUTH_TOKEN"] = keys["claude"]
    # Remove conflicting proxy overrides if any
    env.pop("ANTHROPIC_API_KEY", None)

    if png_path:
        png_abs = os.path.abspath(png_path)
        png_dir = os.path.dirname(png_abs)
        full_prompt = (
            f"Strict blind evaluation: use the Read tool ONLY on `{png_abs}` and NO other files.\n\n"
            + prompt
        )
        cmd = [
            "claude", "-p", full_prompt,
            "--model", cfg["model"],
            "--effort", cfg.get("effort", "high"),
            "--no-session-persistence",
            "--allowedTools", "Read",
            "--add-dir", png_dir,
            "--output-format", "json",
        ]
        cwd = png_dir
    else:
        eff = cfg.get("effort", "high") if is_draw else "low"
        cmd = [
            "claude", "-p", prompt,
            "--model", cfg["model"],
            "--effort", eff,
            "--no-session-persistence",
            "--tools", "",
            "--output-format", "json",
        ]
        cwd = tempfile.gettempdir()

    t0 = time.time()
    last_err = ""
    non_native_hits = 0
    for att in range(1, max_retries + 1):
        try:
            proc = subprocess.run(
                cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=cfg.get("timeout", 240),
            )
            elapsed = round(time.time() - t0, 2)
            if proc.returncode == 0 and proc.stdout.strip():
                j = json.loads(proc.stdout)
                text = (j.get("result") or "").strip()
                usage = j.get("usage") or {}
                mu = j.get("modelUsage") or {}
                mv = next(iter(mu.keys()), cfg["model"]) if isinstance(mu, dict) else cfg["model"]
                tt = (usage.get("output_tokens_details") or {}).get("thinking_tokens", 0)
                if text and not j.get("is_error"):
                    return {
                        "ok": True,
                        "status": 200,
                        "model_version": mv,
                        "elapsed_s": elapsed,
                        "attempts": att,
                        "thinking_tokens": tt,
                        "output_tokens": usage.get("output_tokens", 0),
                        "cost_usd": j.get("total_cost_usd"),
                        "usage": usage,
                        "text": text,
                    }
                last_err = f"empty_or_error(is_error={j.get('is_error')}): {text[:120]}"
            else:
                last_err = f"rc={proc.returncode} err={proc.stderr[:220]} out={proc.stdout[:120]}"
        except Exception as e:
            last_err = str(e)
            reset_session()
        time.sleep(min(20, 3 * att))
    return {"ok": False, "status": -1, "elapsed_s": round(time.time() - t0, 2), "attempts": max_retries, "text": "", "error": last_err}


def call_openai_stream(cfg, prompt, png_path=None, is_draw=False, max_retries=8):
    keys = get_keys()
    primary_key = keys[cfg["key_name"]]
    fb_key = keys.get(cfg.get("fb_key_name", ""), "") if cfg.get("fb_key_name") else ""

    content = []
    if png_path:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(png_path)}"}})
    content.append({"type": "text", "text": prompt})

    is_text_only = (png_path is None) and (not is_draw)
    rsn_eff = cfg.get("draw_reasoning_effort") if is_draw else cfg.get("reasoning_effort")
    payload = {
        "model": cfg["model"],
        "max_completion_tokens": 512 if is_text_only else cfg.get("max_tokens", 16384),
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": content}],
    }
    if is_text_only and "deepseek" in cfg["model"].lower():
        payload["thinking"] = {"type": "disabled"}
    elif is_text_only and "gpt" in cfg["model"].lower():
        payload["reasoning_effort"] = "low"
    elif rsn_eff:
        payload["reasoning_effort"] = rsn_eff

    t0 = time.time()
    last_err = ""
    non_native_hits = 0
    for att in range(1, max_retries + 1):
        key = primary_key if (att <= 3 or not fb_key) else fb_key
        try:
            t_req = time.time()
            wall_lim = cfg.get("timeout", 300)
            r = get_session().post(
                BASE_OAI,
                headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
                json=payload, stream=True, timeout=(15, 90),
            )
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:220]}"
                time.sleep(min(20, 2 * att))
                continue
            txt_parts, rsn_parts = [], []
            usage, mv = {}, cfg["model"]
            for ln in r.iter_lines(decode_unicode=True):
                if time.time() - t_req > wall_lim:
                    r.close()
                    raise TimeoutError(f"oai_stream_wall_timeout>{wall_lim}s")
                if not ln or not ln.startswith("data: "):
                    continue
                s = ln[6:].strip()
                if s == "[DONE]":
                    break
                try:
                    d = json.loads(s)
                except Exception:
                    continue
                if d.get("model"):
                    mv = d["model"]
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices", []):
                    dl = ch.get("delta", {})
                    if dl.get("content"):
                        txt_parts.append(dl["content"])
                    if dl.get("reasoning_content"):
                        rsn_parts.append(dl["reasoning_content"])
            text = "".join(txt_parts).strip()
            rsn_text = "".join(rsn_parts)
            ctd = usage.get("completion_tokens_details") or {}
            tt = ctd.get("reasoning_tokens", 0)
            if text:
                return {
                    "ok": True,
                    "status": 200,
                    "model_version": mv,
                    "elapsed_s": round(time.time() - t0, 2),
                    "attempts": att,
                    "thinking_tokens": tt,
                    "thinking_chars": len(rsn_text),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "usage": usage,
                    "text": text,
                }
            # Model exhausted completion tokens purely inside reasoning without emitting final text -> return ok=True with empty text (model failure, not gateway!)
            if tt > 0 and usage.get("completion_tokens", 0) >= cfg.get("max_tokens", 16384) - 64:
                return {
                    "ok": True,
                    "status": 200,
                    "model_version": mv,
                    "elapsed_s": round(time.time() - t0, 2),
                    "attempts": att,
                    "thinking_tokens": tt,
                    "thinking_chars": len(rsn_text),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "usage": usage,
                    "text": "",
                    "truncated_thinking": True,
                }
            last_err = f"empty_stream(tt={tt})"
        except Exception as e:
            last_err = str(e)
            reset_session()
        time.sleep(min(20, 3 * att))
    return {"ok": False, "status": -1, "elapsed_s": round(time.time() - t0, 2), "attempts": max_retries, "text": "", "error": last_err}


def call_anthropic_stream(cfg, prompt, png_path=None, is_draw=False, max_retries=8):
    keys = get_keys()
    key = keys[cfg["key_name"]]
    content = []
    if png_path:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64_png(png_path)}})
    content.append({"type": "text", "text": prompt})

    is_text_only = (png_path is None) and (not is_draw)
    tb = cfg.get("draw_thinking_budget") if is_draw else cfg.get("thinking_budget", 4096)
    payload = {
        "model": cfg["model"],
        "max_tokens": 4096 if is_text_only else cfg.get("max_tokens", 24576),
        "stream": True,
        "messages": [{"role": "user", "content": content}],
    }
    if tb and tb > 0 and not is_text_only:
        payload["thinking"] = {"type": "enabled", "budget_tokens": tb}

    t0 = time.time()
    last_err = ""
    non_native_hits = 0
    for att in range(1, max_retries + 1):
        try:
            t_req = time.time()
            wall_lim = cfg.get("timeout", 300)
            r = get_session().post(
                BASE_ANTH,
                headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json=payload, stream=True, timeout=(15, 90),
            )
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:220]}"
                time.sleep(min(20, 2 * att))
                continue
            txt_parts, thk_parts = [], []
            usage, mv = {}, cfg["model"]
            for ln in r.iter_lines(decode_unicode=True):
                if time.time() - t_req > wall_lim:
                    r.close()
                    raise TimeoutError(f"anth_stream_wall_timeout>{wall_lim}s")
                if not ln or not ln.startswith("data: "):
                    continue
                s = ln[6:].strip()
                if s == "[DONE]":
                    break
                try:
                    d = json.loads(s)
                except Exception:
                    continue
                tp = d.get("type")
                if tp == "message_start":
                    msg = d.get("message") or {}
                    if msg.get("model"):
                        mv = msg["model"]
                    usage.update(msg.get("usage") or {})
                elif tp == "content_block_delta":
                    dl = d.get("delta") or {}
                    if dl.get("type") == "text_delta":
                        txt_parts.append(dl.get("text", ""))
                    elif dl.get("type") == "thinking_delta":
                        thk_parts.append(dl.get("thinking", ""))
                elif tp == "message_delta":
                    usage.update(d.get("usage") or {})
            text = "".join(txt_parts).strip()
            thk_text = "".join(thk_parts)
            oai_u = ((usage.get("billing_usage") or {}).get("openai_usage") or {})
            tt = ((oai_u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
            out_tok = usage.get("output_tokens") or oai_u.get("completion_tokens") or 0
            if text:
                return {
                    "ok": True,
                    "status": 200,
                    "model_version": mv,
                    "elapsed_s": round(time.time() - t0, 2),
                    "attempts": att,
                    "thinking_tokens": tt,
                    "thinking_chars": len(thk_text),
                    "output_tokens": out_tok,
                    "usage": usage,
                    "text": text,
                }
            if out_tok >= cfg.get("max_tokens", 24576) - 64:
                return {
                    "ok": True,
                    "status": 200,
                    "model_version": mv,
                    "elapsed_s": round(time.time() - t0, 2),
                    "attempts": att,
                    "thinking_tokens": tt,
                    "thinking_chars": len(thk_text),
                    "output_tokens": out_tok,
                    "usage": usage,
                    "text": "",
                    "truncated_thinking": True,
                }
            last_err = f"empty_anth_stream(out_tok={out_tok})"
        except Exception as e:
            last_err = str(e)
            reset_session()
        time.sleep(min(20, 3 * att))
    return {"ok": False, "status": -1, "elapsed_s": round(time.time() - t0, 2), "attempts": max_retries, "text": "", "error": last_err}


def call_gemini_v1beta(cfg, prompt, png_path=None, is_draw=False, max_retries=24):
    keys = get_keys()
    primary_key = keys[cfg["key_name"]]

    parts = []
    if png_path:
        parts.append({"inline_data": {"mime_type": "image/png", "data": _b64_png(png_path)}})
    parts.append({"text": prompt})

    is_text_only = (png_path is None) and (not is_draw)
    t_lvl = "LOW" if is_text_only else (cfg.get("draw_thinking_level", "HIGH") if is_draw else cfg.get("thinking_level", "MEDIUM"))
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "maxOutputTokens": 2048 if is_text_only else cfg.get("max_tokens", 32768),
            "thinkingConfig": {"thinkingLevel": t_lvl, "includeThoughts": True},
        },
    }
    url = f"{BASE_GEM}/{cfg['model']}:streamGenerateContent?alt=sse"

    t0 = time.time()
    last_err = ""
    non_native_hits = 0
    for att in range(1, max_retries + 1):
        try:
            t_req = time.time()
            wall_lim = cfg.get("timeout", 300)
            r = get_session().post(
                url,
                headers={"x-goog-api-key": primary_key, "content-type": "application/json"},
                json=payload, stream=True, timeout=(15, 90),
            )
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:220]}"
                # Fail fast on quota exhaustion or invalid token instead of burning retries
                if r.status_code in (401, 403) and ("quota" in r.text.lower() or "invalid token" in r.text.lower()):
                    break
                time.sleep(min(25, 2 * att))
                continue
            thk_parts, txt_parts = [], []
            um, mv_raw, finish = {}, None, ""
            for ln in r.iter_lines(decode_unicode=True):
                if time.time() - t_req > wall_lim:
                    r.close()
                    raise TimeoutError(f"gem_sse_wall_timeout>{wall_lim}s")
                if not ln or not ln.startswith("data: "):
                    continue
                s = ln[6:].strip()
                if not s or s == "[DONE]":
                    continue
                try:
                    d = json.loads(s)
                except Exception:
                    continue
                if d.get("modelVersion"):
                    mv_raw = d["modelVersion"]
                if d.get("usageMetadata"):
                    um.update(d["usageMetadata"])
                for cand in (d.get("candidates") or []):
                    if cand.get("finishReason"):
                        finish = cand["finishReason"]
                    for p in ((cand.get("content") or {}).get("parts") or []):
                        if p.get("thought") and p.get("text"):
                            thk_parts.append(p["text"])
                        elif p.get("text"):
                            txt_parts.append(p["text"])
            tt = um.get("thoughtsTokenCount") or 0
            thk = "".join(thk_parts)
            txt = "".join(txt_parts).strip()
            src = (um.get("billing_usage") or {}).get("source")
            # Strict native Google official channel verification:
            # Reject any relay/degraded node lacking native modelVersion, rewritten to oai_chat/gemini_chat,
            # or returning thoughtsTokenCount==0 on visual/drawing tasks.
            if not mv_raw or src in ("oai_chat", "gemini_chat"):
                last_err = f"non_native_node(mv={mv_raw}, src={src}, tt={tt})"
                non_native_hits += 1
                if non_native_hits >= 5:
                    break
                time.sleep(0.5)
                continue
            if (not is_text_only) and tt <= 0:
                last_err = f"no_native_thoughts(mv={mv_raw}, tt={tt}, th_ch={len(thk)})"
                time.sleep(0.5)
                continue
            if txt:
                return {
                    "ok": True,
                    "status": 200,
                    "model_version": mv_raw,
                    "raw_model_version": mv_raw,
                    "verified_native_google": True,
                    "thinking_level": t_lvl,
                    "elapsed_s": round(time.time() - t0, 2),
                    "attempts": att,
                    "thinking_tokens": tt,
                    "thinking_chars": len(thk),
                    "output_tokens": um.get("candidatesTokenCount", 0),
                    "usage": um,
                    "text": txt,
                    "channel": "official_google_sse",
                }
            last_err = f"empty_sse(mv={mv_raw}, tt={tt}, finish={finish})"
        except Exception as e:
            last_err = str(e)
            reset_session()
        time.sleep(min(25, 3 * att))
    return {"ok": False, "status": -1, "elapsed_s": round(time.time() - t0, 2), "attempts": max_retries, "text": "", "error": last_err}


def call_model(model_tag, prompt, png_path=None, task_type="open_word", is_draw=False):
    cfg = MODEL_CONFIGS[model_tag]
    b = cfg["backend"]
    if b == "claude_cli":
        res = call_claude_cli(cfg, prompt, png_path=png_path, is_draw=is_draw)
    elif b == "openai_stream":
        res = call_openai_stream(cfg, prompt, png_path=png_path, is_draw=is_draw)
    elif b == "anthropic_stream":
        res = call_anthropic_stream(cfg, prompt, png_path=png_path, is_draw=is_draw)
    elif b == "gemini_v1beta":
        res = call_gemini_v1beta(cfg, prompt, png_path=png_path, is_draw=is_draw)
    else:
        raise ValueError(f"Unknown backend: {b}")

    if res.get("ok"):
        ans, valid = extract_final_answer(res.get("text", ""), task_type=task_type)
        res["final_answer"] = ans
        res["valid_format"] = valid
    else:
        res["final_answer"] = ""
        res["valid_format"] = False
    return res
