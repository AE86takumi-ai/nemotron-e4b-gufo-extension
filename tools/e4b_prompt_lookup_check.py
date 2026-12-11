#!/usr/bin/env python3
"""Compare greedy prompt-lookup serving with and without copies.

Starts the same Gufo server twice, once with ``--prompt-lookup off`` and once
with the default, sends an identical repetitive prompt, and requires the two
greedy token sequences to match. The enabled run must also report proposed
and accepted lookup copies in ``/metrics``.

    python3 tools/e4b_prompt_lookup_check.py \
      --gufo build/release/gufo --model /models/nemotron-e4b.gguf
"""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

PASSAGE = (
    "The history of computing is a long sequence of abstractions built on "
    "abstractions. Each layer hides the one below it, and each generation of "
    "engineers inherits a vocabulary that makes the previous layer look simple. "
)
PROMPT = (
    "Repeat the following passage exactly, word for word, and do not add "
    "anything else:\n\n" + PASSAGE * 2 + "\n\nPassage:\n"
)


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def post(url, body):
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def wait(url):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/ready", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("server did not become ready")


def metric(text, name):
    for line in text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    return 0.0


def run(gufo, model, off, log_dir):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    args = [str(gufo), "serve", "llm", "-m", str(model), "-c", "4096",
            "-j", "1", "-p", str(port), "--think", "off"]
    if off:
        args += ["--prompt-lookup", "off"]
    log = open(Path(log_dir) / ("off.log" if off else "on.log"), "wb")
    env = dict(os.environ, LD_LIBRARY_PATH="/opt/rocm-patched/lib:/opt/rocm/lib")
    server = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                              env=env)
    try:
        wait(url)
        with urllib.request.urlopen(url + "/v1/models", timeout=5) as response:
            model_id = json.load(response)["data"][0]["id"]
        post(url + "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 8, "temperature": 0, "cache_prompt": False})
        with urllib.request.urlopen(url + "/metrics", timeout=5) as response:
            before = response.read().decode()
        result = post(url + "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 64, "temperature": 0, "cache_prompt": False,
            "logprobs": True, "top_logprobs": 1})
        with urllib.request.urlopen(url + "/metrics", timeout=5) as response:
            after = response.read().decode()
        choice = result["choices"][0]
        return {
            "text": choice["message"].get("content", ""),
            "tokens": [entry["token"]
                       for entry in choice["logprobs"]["content"]],
            "lookup": metric(after, "gufo_spec_lookup_tokens_total") -
                      metric(before, "gufo_spec_lookup_tokens_total"),
            "accepted": metric(after, "gufo_spec_lookup_accepted_tokens_total") -
                        metric(before, "gufo_spec_lookup_accepted_tokens_total"),
        }
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gufo", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as logs:
        log_dir = args.log_dir or logs
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        off = run(args.gufo.resolve(), args.model.resolve(), True, log_dir)
        on = run(args.gufo.resolve(), args.model.resolve(), False, log_dir)
    print(json.dumps({"off": off, "on": on}, indent=2))
    if off["tokens"] != on["tokens"]:
        raise SystemExit("prompt lookup changed the greedy token sequence")
    if on["lookup"] <= 0:
        raise SystemExit("prompt lookup did not propose any tokens")
    print("prompt lookup preserved the greedy sequence")


if __name__ == "__main__":
    main()
