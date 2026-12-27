"""Benchmark a running Glimmer server with fixed, visible-only chat histories."""

import argparse
import hashlib
import json
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

QUESTIONS = (
    "Review this function in three short sentences. Explain what happens to a late reply and why users "
    "might see old data. Do not include code.",
    "Propose a minimal fix with a generation counter. Explain it in three concise sentences, without code.",
    "List three short steps for a deterministic regression test for your fix. No code.",
    "Summarize the reviewed bug and your fix in a one-sentence commit message. Output the message only.",
)
DWELL = 0.75


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def counters(base):
    with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
        return {k: int(v) for k, v in (line.split() for line in response.read().decode().splitlines())
                if k.startswith("glimmer_read_ahead_")}


def request(base, messages, seed):
    body = dict(model="Muse-Glimmer-1.5", messages=messages, current_date="2026-12-27", seed=seed,
                max_tokens=1024, temperature=0, top_k=1, reasoning_effort="low", stream=True,
                stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    reasoning, content = [], []
    first = visible = finish = usage = None
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                if delta.get("content"):
                    content.append(delta["content"])
                    if visible is None:
                        visible = time.monotonic()
                if first is None and (content or reasoning):
                    first = time.monotonic()
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("Incomplete event stream")
    end = time.monotonic()
    result = "".join(content)
    if not result.strip() or not reasoning or not usage or finish != "stop":
        raise RuntimeError(f"Expected a completed thinking turn with visible text, got {finish} and {usage}")
    record = dict(request_sha256=digest(body), sha256=digest(["".join(reasoning), result]),
                  visible_sha256=digest(result), completion_tokens=usage["completion_tokens"],
                  prompt_tokens=usage["prompt_tokens"], cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
                  ttft_s=first - start, first_visible_s=visible - start, total_s=end - start)
    messages.append(dict(role="assistant", content=result))
    return record


def wave(base, concurrency):
    nonce = f"s4-review-{concurrency:02d}-B710"
    system = f"You review asynchronous Python code. Be concise. Review group {nonce}."
    histories = [[dict(role="system", content=system)] for _ in range(concurrency)]
    batches = []
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for index, question in enumerate(QUESTIONS):
            if index:
                time.sleep(DWELL)  # Same idle time in both arms, regardless of priming progress.
            before = counters(base)
            barrier = threading.Barrier(concurrency)

            def turn(i):
                source = (f"File cache_{i}.py\nasync def refresh_{i}(key):\n    value = await fetch(key)\n"
                          "    cache[key] = value\n\nThe same key may be refreshed concurrently.\n")
                histories[i].append(dict(role="user", content=("" if index else source) + question))
                barrier.wait(timeout=10)
                return request(base, histories[i], 11400 + 100 * concurrency + 10 * index + i)

            begin = time.monotonic()
            records = list(pool.map(turn, range(concurrency)))
            wall = time.monotonic() - begin
            delta = {k: v - before[k] for k, v in counters(base).items()}
            batches.append(dict(turn=index + 1, wall_s=wall, metrics=delta, requests=records))
    elapsed = time.monotonic() - start
    followups = [r for b in batches[1:] for r in b["requests"]]
    times = sorted(r["ttft_s"] for r in followups)
    return dict(c=concurrency, nonce=nonce, dwell_s=DWELL, client_wall_s=elapsed,
                next_wave_s=sum(b["wall_s"] for b in batches[1:]),
                next_p50_s=statistics.median(times), next_p90_s=times[int(0.9 * len(times))],
                next_visible_p50_s=statistics.median(r["first_visible_s"] for r in followups),
                hits=sum(b["metrics"]["glimmer_read_ahead_hits"] for b in batches[1:]), all_turns=batches)


def identities(group):
    return [(r["request_sha256"], r["sha256"], r["completion_tokens"])
            for batch in group["all_turns"] for r in batch["requests"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8888")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compare", type=Path, help="JSON from a fresh server with --no-read-ahead")
    args = parser.parse_args()
    baseline = json.loads(args.compare.read_text()) if args.compare else None
    rows = []
    for c in (1, 2, 4, 8):
        row = wave(args.base, c)
        if baseline:
            ref = next(r for r in baseline if r["c"] == c)
            row.update(identical=identities(row) == identities(ref),
                       ttft_speedup=ref["next_p50_s"] / row["next_p50_s"],
                       wall_speedup=ref["client_wall_s"] / row["client_wall_s"])
        rows.append(row)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
        print({k: v for k, v in row.items() if k != "all_turns"}, flush=True)
        time.sleep(DWELL)
    if baseline and (not all(r["identical"] for r in rows) or any(r["hits"] for r in baseline)
                     or not sum(r["hits"] for r in rows)):
        raise RuntimeError("Check matching histories, response hashes and read-ahead hits")


if __name__ == "__main__":
    main()
