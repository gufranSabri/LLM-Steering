# LLM-judge plumbing: Novita (OpenAI-compatible), OpenAI, or a local Ollama server, with a content-addressed JSONL cache.

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable

from src._vendor.logger import get_logger
from src._vendor.progress import progress

log = get_logger(__name__)

NOVITA_BASE_URL = "https://api.novita.ai/openai"
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2
REQUEST_TIMEOUT = 30
MAX_UNSCORED = 5
OLLAMA_NUM_CTX = 4096
OLLAMA_LOAD_TIMEOUT = 900
JUDGE_CONCURRENCY = int(os.environ.get("JUDGE_CONCURRENCY", "8"))


def _load_dotenv(path) -> None:
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


@lru_cache(maxsize=2)
def _openai_client(env_var: str, base_url: str | None):
    from openai import OpenAI
    from src.config import REPO_ROOT

    _load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get(env_var)
    if not api_key:
        raise RuntimeError(f"{env_var} not set. Add it to .env (repo root) or export it in your shell.")
    return OpenAI(api_key=api_key, base_url=base_url)


def _novita_chat(model_name: str, messages: list[dict]) -> str:
    response = _openai_client("NOVITA_API_KEY", NOVITA_BASE_URL).chat.completions.create(
        model=model_name, messages=messages, temperature=0, max_tokens=100, extra_body={"enable_thinking": False},
    )
    return response.choices[0].message.content or ""


def _openai_chat(model_name: str, messages: list[dict]) -> str:
    response = _openai_client("OPENAI_API_KEY", None).chat.completions.create(model=model_name, messages=messages)
    return response.choices[0].message.content or ""


def _ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    return host if host.startswith("http") else f"http://{host}"


def _ollama_post(path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(_ollama_host() + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _ollama_chat(model_name: str, messages: list[dict], timeout: float = REQUEST_TIMEOUT) -> str:
    out = _ollama_post("/api/chat", {
        "model": model_name, "messages": messages, "stream": False, "think": False, "keep_alive": "60m",
        "options": {"temperature": 0, "num_predict": 16, "num_ctx": OLLAMA_NUM_CTX},
    }, timeout)
    return out["message"]["content"] or ""


def _ollama_ready(model_name: str) -> None:
    # Started on first use, after the experiment model is released, so the two never share the GPU.
    host = _ollama_host()
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=3):
            pass
    except OSError:
        log.info("Ollama: server not up, starting it now (scripts/ollama.sh serve)")
        subprocess.run(["bash", "scripts/ollama.sh", "serve"], check=True)
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=10) as resp:
            names = {m["name"] for m in json.loads(resp.read()).get("models", [])}
    except OSError as e:
        raise RuntimeError(f"no Ollama server at {host} ({e}); start it with `bash scripts/ollama.sh serve`") from e
    if model_name not in names and f"{model_name}:latest" not in names:
        raise RuntimeError(f"{model_name} is not pulled on {host} (has {sorted(names)}); run `bash scripts/ollama.sh pull {model_name}`")
    log.info("Ollama: loading %s onto the GPU (can take a few minutes)", model_name)
    _ollama_post("/api/generate", {"model": model_name, "keep_alive": "60m", "options": {"num_ctx": OLLAMA_NUM_CTX}}, OLLAMA_LOAD_TIMEOUT)
    # The first answer after loading can take over a minute, longer than a judge query may wait, and a query that fails is scored 0.
    _ollama_chat(model_name, [{"role": "user", "content": "Reply with the single digit 1."}], OLLAMA_LOAD_TIMEOUT)


def _cache_model(backend: str, model_name: str) -> str:
    return f"{backend}/{model_name}" if backend in ("ollama", "openai") else model_name


def _get_chat(backend: str, model_name: str):
    if backend == "ollama":
        _ollama_ready(model_name)
        return partial(_ollama_chat, model_name), _cache_model(backend, model_name)
    if backend == "openai":
        return partial(_openai_chat, model_name), _cache_model(backend, model_name)
    return partial(_novita_chat, model_name), _cache_model(backend, model_name)


def _do_request(chat, messages, result_box) -> None:
    # Runs in a worker thread so a hard wall-clock deadline holds even if the client's own timeout never fires.
    try:
        result_box["content"] = chat(messages)
    except Exception as e:  # noqa: BLE001
        result_box["error"] = e


def _query(chat, messages: list[dict], parse: Callable[[str], object | None]):
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        result_box: dict = {}
        worker = threading.Thread(target=_do_request, args=(chat, messages, result_box), daemon=True)
        worker.start()
        worker.join(timeout=REQUEST_TIMEOUT)
        if worker.is_alive():
            last_err = f"request hard-hung past {REQUEST_TIMEOUT}s"
        elif "error" in result_box:
            last_err = str(result_box["error"])
        else:
            parsed = parse(result_box["content"].strip())
            if parsed is not None:
                return parsed
            last_err = f"unparseable response: content={result_box['content']!r}"
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY_SECONDS)
    print(f"    WARNING: giving up after {MAX_RETRIES} attempts ({last_err})", file=sys.stderr)
    return None


def _load_cache(path: Path) -> dict:
    cache: dict = {}
    if not path.exists():
        return cache
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cache[rec["key"]] = rec["value"]
    return cache


def check_judge(backend: str, model_name: str) -> None:
    # Fails before any compute if an API judge is unusable (missing package, bad key, unknown model); Ollama is checked when judging starts.
    if backend == "ollama":
        return
    chat, _ = _get_chat(backend, model_name)
    reply = chat([{"role": "user", "content": "Reply with the single digit 1."}])
    if "1" not in reply:
        raise RuntimeError(f"judge check: {backend}/{model_name} replied {reply[:200]!r} instead of the digit 1")
    log.info("judge check: %s/%s replied %r", backend, model_name, reply.strip()[:20])


def release_judge(backend: str, model_name: str) -> None:
    # Unloads the Ollama model so the next run's eval model gets the whole GPU.
    if backend != "ollama":
        return
    try:
        _ollama_post("/api/generate", {"model": model_name, "keep_alive": 0}, REQUEST_TIMEOUT)
    except OSError as e:
        log.warning("Ollama: could not unload %s (%s)", model_name, e)


def _keys(system_prompt: str, user_inputs: list[str], model_name: str, backend: str) -> list[str]:
    cache_model = _cache_model(backend, model_name)
    return [hashlib.sha256(json.dumps([cache_model, system_prompt, u]).encode("utf-8")).hexdigest() for u in user_inputs]


def judge_batch(name: str, system_prompt: str, user_inputs: list[str], parse: Callable[[str], object | None],
                fallback, model_name: str, backend: str, cache_path: Path) -> tuple[list, int]:
    # Returns (one parsed value per input, number of failed queries); failed queries get `fallback` and are not cached.
    cache = _load_cache(cache_path)
    keys = _keys(system_prompt, user_inputs, model_name, backend)
    out = [cache.get(k) for k in keys]
    to_query = [i for i, v in enumerate(out) if v is None]
    log.info("judge (%s): %d examples, backend=%s model=%s, %d cached", name, len(user_inputs), backend, model_name, len(out) - len(to_query))
    if not to_query:
        return out, 0
    chat, _ = _get_chat(backend, model_name)

    n_failed = 0
    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as cache_f, ThreadPoolExecutor(max_workers=JUDGE_CONCURRENCY) as pool:
        futures = {
            pool.submit(_query, chat, system + [{"role": "user", "content": user_inputs[i]}], parse): i
            for i in to_query
        }
        for future in progress(as_completed(futures), desc=f"judge ({name})", ncols=100, total=len(futures)):
            i = futures[future]
            value = future.result()
            if value is None:
                n_failed += 1
                out[i] = fallback
                continue
            cache_f.write(json.dumps({"key": keys[i], "value": value}) + "\n")
            cache_f.flush()
            out[i] = value
    # A few answers the judge never scores properly must not stop a run whose other answers are all in the cache.
    if n_failed == len(to_query) and n_failed > MAX_UNSCORED:
        raise RuntimeError(f"judge ({name}): all {n_failed} queries to {backend}/{model_name} failed; see the warnings above")
    if n_failed:
        log.warning("judge (%s): %d/%d queries failed and were scored as %r", name, n_failed, len(user_inputs), fallback)
    return out, n_failed
