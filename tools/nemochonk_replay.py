"""Replay synthetic token IDs against a local llama-server or compare a runz log.
Keep reference JSON, runz logs and input CSVs private; the report contains hashes only.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.request

CASES = (("short1", 2048, 96), ("steady", 2048, 96), ("long", 63488, 256))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def inputs(mid, long):
    def read(path, n):
        values = list(map(int, path.read_text().strip().split(",")))
        check(len(values) == n and all(0 <= v < 262144 for v in values), str(path))
        return values
    return {2048: read(mid, 2048), 63488: read(long, 63488)}


def baseline(data, port, dest):
    base = f"http://127.0.0.1:{port}"
    ref = {}
    for name, length, count in CASES:
        with urllib.request.urlopen(base + "/slots", timeout=10) as res:
            slots = json.load(res)
        check(len(slots) == 1 and slots[0]["n_ctx"] == 65536 and not slots[0]["is_processing"],
              "Expected one idle 64K slot")
        ids = data[length]
        body = dict(prompt=ids, n_predict=count, temperature=0, seed=42, ignore_eos=True,
                    cache_prompt=False, return_tokens=True, stream=True)
        req = urllib.request.Request(base + "/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        start = time.monotonic()
        ttft = tm = None
        out = []
        with urllib.request.urlopen(req, timeout=900) as res:
            for line in res:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                chunk = json.loads(raw)
                if ttft is None and (chunk.get("tokens") or chunk.get("content")):
                    ttft = time.monotonic() - start
                out.extend(chunk.get("tokens", []))
                if "timings" in chunk:
                    tm = chunk["timings"]
        check(len(out) == count and tm and tm.get("cache_n") == 0 and tm["prompt_n"] == length, name)
        ref[name] = dict(ids=out, sha256=digest(out), prompt_hash=digest(ids), timings=tm, ttft=ttft)
    os.umask(0o077)
    with dest.open("x") as f:
        json.dump(ref, f)


def compare(data, reference, log):
    ref = json.loads(reference.read_text())
    lines = log.read_text(errors="replace").splitlines()
    check(any("loaded: 2 GPUs by layers," in x and "chunk 2048 | ctx 65536" in x for x in lines),
          "Missing two-GPU, 64K, chunk 2048 load record")
    result = {}
    for i, (name, n, k) in enumerate(CASES):
        def fields(tag):
            hits = [row.split()[2:] for row in lines if row.startswith(f"{tag} {i} ")]
            check(len(hits) == 1, f"{tag} {i}: incomplete or combined runs")
            return hits[0]

        sy = ref[name]
        tm = sy["timings"]
        check(fields("BEGIN") == [str(n)] and sy["prompt_hash"] == digest(data[n]), name + " input")
        check(tm["cache_n"] == 0 and tm["prompt_n"] == n and tm["predicted_n"] == k, name + " cache/count")
        a, b = sy["ids"], list(map(int, fields("IDS")))
        check(len(a) == len(b) == k and digest(a) == sy["sha256"], name + " outputs")
        check(all(0 <= t < 262144 for t in a + b), "Token out of range")
        row = dict(input_tokens=n, output_tokens=k, input_hash=sy["prompt_hash"],
                   sycl_hash=digest(a), inferzero_hash=digest(b), exact=(a == b),
                   equal_positions=sum(x == y for x, y in zip(a, b)),
                   first_difference_1_based=next((j for j, xy in enumerate(zip(a, b), 1) if xy[0] != xy[1]), None),
                   drafts=tm.get("draft_n"), accepted=tm.get("draft_n_accepted"))
        for step, key, units in (("PREFILL", "prompt", n), ("DECODE", "predicted", k - 1)):
            ms, card0, card1 = fields(step)
            launches = [int(card0), int(card1)]
            check(min(launches) > 0 and math.isfinite(float(ms)) and float(ms) > 0, step)
            sycl = units * 1000 / tm[key + "_ms"]
            iz = units * 1000 / float(ms)
            check(math.isclose(sycl, tm[key + "_per_second"], rel_tol=0.0001), "Timing convention")
            row[step.lower()] = dict(sycl_tps=round(sycl, 4), inferzero_tps=round(iz, 4),
                                     change_pct=round(100 * (iz / sycl - 1), 2),
                                     sycl_ms=tm[key + "_ms"], inferzero_ms=float(ms),
                                     inferzero_launches=launches)
        result[name] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "compare"])
    parser.add_argument("mid", type=Path)
    parser.add_argument("long", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    prompts = inputs(args.mid, args.long)
    if args.mode == "baseline":
        baseline(prompts, args.port, args.reference)
    elif args.log:
        print(json.dumps(compare(prompts, args.reference, args.log), indent=2))
    else:
        parser.error("compare requires --log")
