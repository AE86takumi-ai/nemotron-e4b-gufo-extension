#!/usr/bin/env python3
"""Measure four concurrent E4B HTTP requests with and without DFlash.

Each cohort sends four identical-length requests at once (four sessions), with
greedy sampling, thinking off and fresh prompts. The wall time runs from the
first request to the last response; the aggregate rate is four times the
requested output divided by that wall time. Per-request prefill/decode rates
come from each response's ``timings`` block.

    python3 tools/e4b_dflash_c4_bench.py --gufo build/release/gufo \
      --model /models/nemotron-e4b.gguf --dflash /models/dflash-Q8_0.gguf
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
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
LANES = 4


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


def complete(url, model, prompt, max_tokens=128):
    return post(url + "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "cache_prompt": False,
    })


def cohort(url, model, prompts):
    before = metrics(url)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=LANES) as pool:
        results = list(pool.map(
            lambda prompt: complete(url, model, prompt), prompts))
    wall = time.monotonic() - start
    after = metrics(url)
    timings = [result["timings"] for result in results]
    choices = [result["choices"][0] for result in results]
    for choice in choices:
        if choice["finish_reason"] != "length":
            raise RuntimeError("a concurrent request did not reach 128 tokens")
    total = sum(t["predicted_n"] for t in timings)
    return {
        "wall_s": wall,
        "aggregate_tps": total / wall,
        "decode_tps": statistics.mean(
            t["predicted_n"] / (t["predicted_ms"] / 1000) for t in timings),
        "prefill_tps": statistics.mean(
            t["prompt_n"] / (t["prompt_ms"] / 1000) for t in timings),
        "prompt_n": [t["prompt_n"] for t in timings],
        "predicted_n": [t["predicted_n"] for t in timings],
        "drafted": after.get("drafted", 0) - before.get("drafted", 0),
        "accepted": after.get("accepted", 0) - before.get("accepted", 0),
    }


def plans(log_path):
    text = Path(log_path).read_text(errors="replace")
    found = []
    for match in re.finditer(r"plan=([^ ]+)", text):
        found.append(match.group(1))
    return sorted(set(found))


def run(gufo, model, dflash, mode, repetitions, log_dir):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    args = [str(gufo), "serve", "llm", "-m", str(model), "-c", "16384",
            "-j", str(LANES), "-p", str(port), "--think", "off",
            "--prompt-lookup", "off", "--log-level", "info"]
    if mode == "dflash":
        args += ["--speculative", "dflash2", "--dflash-model", str(dflash)]
    log_path = Path(log_dir) / f"c4-{mode}.log"
    log = open(log_path, "wb")
    env = dict(os.environ,
               LD_LIBRARY_PATH="/opt/rocm-patched/lib:/opt/rocm/lib")
    server = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                              env=env)
    try:
        wait(url)
        with urllib.request.urlopen(url + "/v1/models", timeout=5) as response:
            model_id = json.load(response)["data"][0]["id"]
        warm = [f"Request {lane}. {PROSE * DEPTHS['2k'][0]}"
                for lane in range(LANES)]
        cohort(url, model_id, warm)
        rows = []
        for workload in ("prose", "repetition"):
            for depth, (repeats, expected) in DEPTHS.items():
                prompts = [
                    f"Request {lane}. {PROSE * repeats}"
                    if workload == "prose"
                    else REPETITION + BASE * repeats
                    for lane in range(LANES)
                ]
                samples = [
                    cohort(url, model_id, prompts)
                    for _ in range(repetitions)
                ]
                for sample in samples:
                    if workload == "prose" and any(
                            n != expected for n in sample["prompt_n"]):
                        raise RuntimeError(
                            f"{mode} {workload} {depth}: prompt_n="
                            f"{sample['prompt_n']}, expected {expected}")
                    if any(n != 128 for n in sample["predicted_n"]):
                        raise RuntimeError(
                            f"{mode} {workload} {depth}: predicted_n="
                            f"{sample['predicted_n']}")
                rows.append({
                    "mode": mode,
                    "workload": workload,
                    "depth": depth,
                    "samples": samples,
                    "aggregate_tps": statistics.mean(
                        sample["aggregate_tps"] for sample in samples),
                    "aggregate_sd": statistics.stdev(
                        [sample["aggregate_tps"] for sample in samples])
                    if len(samples) > 1 else 0.0,
                    "decode_tps": statistics.mean(
                        sample["decode_tps"] for sample in samples),
                    "decode_sd": statistics.stdev(
                        [sample["decode_tps"] for sample in samples])
                    if len(samples) > 1 else 0.0,
                    "prefill_tps": statistics.mean(
                        sample["prefill_tps"] for sample in samples),
                    "drafted": sum(sample["drafted"] for sample in samples),
                    "accepted": sum(sample["accepted"] for sample in samples),
                })
        return rows, plans(log_path)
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
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    with tempfile.TemporaryDirectory() as logs:
        log_dir = args.log_dir or logs
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        ar, ar_plans = run(args.gufo.resolve(), args.model.resolve(),
                           args.dflash.resolve(), "ar", args.repetitions,
                           log_dir)
        dflash, dflash_plans = run(args.gufo.resolve(), args.model.resolve(),
                                   args.dflash.resolve(), "dflash",
                                   args.repetitions, log_dir)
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
                "ar_aggregate": a["aggregate_tps"],
                "dflash_aggregate": d["aggregate_tps"],
                "aggregate_gain": (d["aggregate_tps"] / a["aggregate_tps"] - 1)
                * 100,
                "ar_decode": a["decode_tps"],
                "dflash_decode": d["decode_tps"],
                "decode_gain": (d["decode_tps"] / a["decode_tps"] - 1) * 100,
                "ar_prefill": a["prefill_tps"],
                "dflash_prefill": d["prefill_tps"],
                "prefill_gain": (d["prefill_tps"] / a["prefill_tps"] - 1)
                * 100,
                "drafted": d["drafted"],
                "accepted": d["accepted"],
                "acceptance": (d["accepted"] / d["drafted"] * 100)
                if d["drafted"] else 0.0,
            })
    print(json.dumps({
        "ar": ar,
        "dflash": dflash,
        "ar_plans": ar_plans,
        "dflash_plans": dflash_plans,
        "summary": out,
    }, indent=2))


if __name__ == "__main__":
    main()
