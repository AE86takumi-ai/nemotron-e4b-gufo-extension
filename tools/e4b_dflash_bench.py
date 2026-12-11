#!/usr/bin/env python3
"""Measure Gufo E4B autoregressive and DFlash HTTP decode.

The same fresh prompt is sent to a server without speculation
(``--prompt-lookup off``) and to a server with
``--speculative dflash2 --dflash-model``. Both runs use greedy sampling,
thinking off, one session and the same 2K/12K prompt, so the prefill and
decode numbers are directly comparable. Draft counts come from ``/metrics``.

    python3 tools/e4b_dflash_bench.py --gufo build/release/gufo \
      --model /models/nemotron-e4b.gguf --dflash /models/dflash-Q8_0.gguf
"""

import argparse
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.request

BASE = (
    "The history of computing is a long sequence of abstractions built on "
    "abstractions. Each layer hides the one below it, and each generation of "
    "engineers inherits a vocabulary that makes the previous layer look "
    "simple. "
)
PROSE = BASE + "Write a detailed essay about this process, with examples. "
REPETITION = (
    "Repeat the following passage exactly, word for word, and do not add "
    "anything else:\n\n"
)
DEPTHS = {"2k": (41, 2022), "12k": (243, 11920)}


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def post(url, body):
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def wait(url):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/ready", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("server did not become ready")


def metrics(url):
    with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
        text = response.read().decode()
    values = {}
    for line in text.splitlines():
        if line.startswith("llamacpp:spec_decode_num_draft_tokens_total "):
            values["drafted"] = float(line.split()[1])
        elif line.startswith(
                "llamacpp:spec_decode_num_accepted_tokens_total "):
            values["accepted"] = float(line.split()[1])
    return values


def request(url, model, prompt, max_tokens):
    before = metrics(url)
    result = post(url + "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "cache_prompt": False,
    })
    after = metrics(url)
    timings = result["timings"]
    choice = result["choices"][0]
    return {
        "prompt_n": timings["prompt_n"],
        "predicted_n": timings["predicted_n"],
        "prompt_ms": timings["prompt_ms"],
        "predicted_ms": timings["predicted_ms"],
        "prefill_tps": timings["prompt_n"] / (timings["prompt_ms"] / 1000),
        "decode_tps": timings["predicted_n"] / (timings["predicted_ms"] / 1000),
        "finish": choice["finish_reason"],
        "drafted": after.get("drafted", 0) - before.get("drafted", 0),
        "accepted": after.get("accepted", 0) - before.get("accepted", 0),
    }


def run(gufo, model, dflash, mode, repetitions, log_dir):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    args = [str(gufo), "serve", "llm", "-m", str(model), "-c", "16384",
            "-j", "1", "-p", str(port), "--think", "off",
            "--prompt-lookup", "off", "--log-level", "info"]
    if mode == "dflash":
        args += ["--speculative", "dflash2", "--dflash-model", str(dflash)]
    log = open(Path(log_dir) / f"{mode}.log", "wb")
    env = dict(os.environ,
               LD_LIBRARY_PATH="/opt/rocm-patched/lib:/opt/rocm/lib")
    server = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                              env=env)
    try:
        wait(url)
        with urllib.request.urlopen(url + "/v1/models", timeout=5) as response:
            model_id = json.load(response)["data"][0]["id"]
        # Warm the kernels and page cache with the 2K prose prompt.
        request(url, model_id, PROSE * DEPTHS["2k"][0], 8)
        rows = []
        for workload in ("prose", "repetition"):
            for depth, (repeats, expected) in DEPTHS.items():
                prompt = (
                    f"Request 0. {PROSE * repeats}"
                    if workload == "prose"
                    else REPETITION + BASE * repeats
                )
                samples = [
                    request(url, model_id, prompt, 128)
                    for _ in range(repetitions)
                ]
                for sample in samples:
                    if workload == "prose" and sample["prompt_n"] != expected:
                        raise RuntimeError(
                            f"{mode} {workload} {depth}: prompt_n="
                            f"{sample['prompt_n']}, expected {expected}")
                    if sample["predicted_n"] != 128:
                        raise RuntimeError(
                            f"{mode} {workload} {depth}: generated "
                            f"{sample['predicted_n']} tokens")
                rows.append({
                    "mode": mode,
                    "workload": workload,
                    "depth": depth,
                    "samples": samples,
                    "prefill_tps": statistics.mean(
                        sample["prefill_tps"] for sample in samples),
                    "decode_tps": statistics.mean(
                        sample["decode_tps"] for sample in samples),
                    "prefill_sd": statistics.stdev(
                        [sample["prefill_tps"] for sample in samples])
                    if len(samples) > 1 else 0.0,
                    "decode_sd": statistics.stdev(
                        [sample["decode_tps"] for sample in samples])
                    if len(samples) > 1 else 0.0,
                    "drafted": sum(sample["drafted"] for sample in samples),
                    "accepted": sum(sample["accepted"] for sample in samples),
                })
        return rows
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
    parser.add_argument("--dflash", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    with tempfile.TemporaryDirectory() as logs:
        log_dir = args.log_dir or logs
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        ar = run(args.gufo.resolve(), args.model.resolve(),
                 args.dflash.resolve(), "ar", args.repetitions, log_dir)
        dflash = run(args.gufo.resolve(), args.model.resolve(),
                     args.dflash.resolve(), "dflash", args.repetitions, log_dir)
    ar_by_key = {(row["workload"], row["depth"]): row for row in ar}
    dflash_by_key = {
        (row["workload"], row["depth"]): row for row in dflash
    }
    out = []
    for workload in ("prose", "repetition"):
        for depth in DEPTHS:
            a = ar_by_key[(workload, depth)]
            d = dflash_by_key[(workload, depth)]
            if a["samples"][0]["prompt_n"] != d["samples"][0]["prompt_n"]:
                raise RuntimeError(
                    f"{workload} {depth}: AR and DFlash prompts differ")
            out.append({
                "workload": workload,
                "depth": depth,
                "ar_prefill": a["prefill_tps"],
                "dflash_prefill": d["prefill_tps"],
                "prefill_gain": (d["prefill_tps"] / a["prefill_tps"] - 1) * 100,
                "ar_decode": a["decode_tps"],
                "dflash_decode": d["decode_tps"],
                "decode_gain": (d["decode_tps"] / a["decode_tps"] - 1) * 100,
                "drafted": d["drafted"],
                "accepted": d["accepted"],
                "acceptance": (d["accepted"] / d["drafted"] * 100)
                if d["drafted"] else 0.0,
            })
    print(json.dumps({"ar": ar, "dflash": dflash, "summary": out}, indent=2))


if __name__ == "__main__":
    main()
