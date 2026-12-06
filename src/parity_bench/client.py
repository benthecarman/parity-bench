"""OpenAI-compatible streaming client with online loop detection and resume support.

Never sets a `max_tokens` cap below model context: runaway repetitions are stopped
online by `WordLoopWatch` rather than silently truncating long valid reasoning.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any

from openai import OpenAI

DEFAULT_SYSTEM = "You are a helpful assistant."
_WORD_RE = re.compile(r"\S+")
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def _repeat_share(items: list[str], ngram: int = 8) -> float:
    n = len(items) - ngram + 1
    if n <= 0:
        return 0.0
    seen = set(tuple(items[i : i + ngram]) for i in range(n))
    return 1.0 - len(seen) / n


class WordLoopWatch:
    """Lightweight tokenizer-free streaming loop detector over whitespace tokens."""

    def __init__(self) -> None:
        self._words: list[str] = []
        self._next_short = 256
        self._next_long = 2048
        self.degenerate = False
        self.doom_loop = False

    def feed(self, chunk: str) -> bool:
        if not chunk:
            return False
        self._words.extend(_WORD_RE.findall(chunk))
        n = len(self._words)
        if n >= self._next_short:
            self._next_short = n + 32
            if _repeat_share(self._words[-256:], 8) >= 0.85:
                self.degenerate = True
                return True
        if n >= self._next_long:
            self._next_long = n + 256
            for w in (2048, 4096, 16384):
                if n >= w:
                    sl = self._words[-w:]
                    s8 = _repeat_share(sl, 8)
                    if s8 >= 0.85 or (w in (2048, 4096) and s8 >= 0.55 and _repeat_share(sl, 4) >= 0.85):
                        self.degenerate = True
                        self.doom_loop = _repeat_share(self._words[-256:], 8) < 0.85
                        return True
        return False


def split_inline_think(text: str) -> tuple[str, str]:
    """Extract `<think>...</think>` blocks if the server did not split `reasoning_content`."""
    if not text or "<think>" not in text.lower():
        return "", text or ""
    blocks = _THINK_BLOCK_RE.findall(text)
    if blocks:
        resp = _THINK_BLOCK_RE.sub("", text).strip()
        return "\n".join(b.strip() for b in blocks if b.strip()), resp
    # Unclosed <think> (ran out of context / stopped inside reasoning)
    low = text.lower()
    idx = low.find("<think>")
    return text[idx + 7 :].strip(), text[:idx].strip()


def _prompt_key(messages: list[dict[str, str]]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def generate_one(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    *,
    effort: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = 0,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream one chat completion without capping `max_tokens`."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if top_p is not None:
        kwargs["top_p"] = top_p
    if seed is not None:
        kwargs["seed"] = seed

    eb: dict[str, Any] = dict(extra_body or {})
    if top_k is not None and "top_k" not in eb:
        eb["top_k"] = top_k
    if effort is not None and "reasoning_effort" not in eb:
        eb["reasoning_effort"] = effort
    if eb:
        kwargs["extra_body"] = eb

    watch = WordLoopWatch()
    think_parts: list[str] = []
    resp_parts: list[str] = []
    finish = "stop"
    n_chunks = 0

    stream = client.chat.completions.create(**kwargs)
    try:
        for event in stream:
            if not event.choices:
                continue
            ch = event.choices[0]
            if ch.finish_reason:
                finish = ch.finish_reason
            delta = ch.delta
            r_piece = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) or ""
            c_piece = getattr(delta, "content", None) or ""
            if r_piece:
                think_parts.append(r_piece)
                n_chunks += 1
                if watch.feed(r_piece):
                    finish = "loop"
                    break
            if c_piece:
                resp_parts.append(c_piece)
                n_chunks += 1
                if watch.feed(c_piece):
                    finish = "loop"
                    break
    finally:
        try:
            stream.close()
        except Exception:
            pass

    reasoning = "".join(think_parts).strip()
    response = "".join(resp_parts).strip()
    if not reasoning and "<think>" in response.lower():
        reasoning, response = split_inline_think(response)

    return {
        "response": response,
        "reasoning": reasoning,
        "answered": bool(response.strip()) and not watch.degenerate,
        "n_tokens": n_chunks,
        "finish": finish,
        "degenerate": watch.degenerate,
        "doom_loop": watch.doom_loop,
    }


def generate_batch(
    base_url: str,
    model: str,
    inputs: list[str | list[dict[str, str]]],
    *,
    api_key: str = "EMPTY",
    system: str | None = DEFAULT_SYSTEM,
    effort: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = 0,
    concurrency: int = 8,
    partial: Path | None = None,
    extra_body: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run a batch of prompts or conversations concurrently with `.partial.jsonl` resume."""
    convs: list[list[dict[str, str]]] = []
    for inp in inputs:
        if isinstance(inp, str):
            msgs: list[dict[str, str]] = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": inp})
            convs.append(msgs)
        else:
            convs.append(list(inp))

    cached: dict[str, dict[str, Any]] = {}
    if partial is not None and partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                if isinstance(entry, dict) and "key" in entry and "row" in entry:
                    cached[entry["key"]] = entry["row"]
            except json.JSONDecodeError:
                continue

    results: list[dict[str, Any] | None] = [None] * len(convs)
    todo: list[tuple[int, str, list[dict[str, str]]]] = []
    for i, msgs in enumerate(convs):
        k = _prompt_key(msgs)
        if k in cached:
            results[i] = cached[k]
        else:
            todo.append((i, k, msgs))

    if todo:
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=3600.0)
        lock = threading.Lock()
        if partial is not None:
            partial.parent.mkdir(parents=True, exist_ok=True)

        def _worker(item: tuple[int, str, list[dict[str, str]]]) -> None:
            idx, key, msgs = item
            row = generate_one(
                client, model, msgs,
                effort=effort, temperature=temperature, top_p=top_p, top_k=top_k,
                seed=seed, extra_body=extra_body,
            )
            results[idx] = row
            if partial is not None:
                with lock:
                    with partial.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"i": idx, "key": key, "row": row}, ensure_ascii=False) + "\n")

        workers = max(1, min(concurrency, len(todo)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_worker, todo))

    return [r or {} for r in results]
