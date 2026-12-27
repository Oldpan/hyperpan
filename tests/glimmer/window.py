"""Run CPU HTTP fixtures, or gated single-GPU tests. Does not change service state."""

import argparse
import contextlib
import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=("fixture", "kernels", "fp8", "bf16", "sequential", "smoke", "native"))
parser.add_argument("--bin", type=Path, default=Path("build/glimmer-cu130/bin"))
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--logs", type=Path, required=True)
a = parser.parse_args()
a.logs.mkdir(exist_ok=True, parents=True)
cpu = a.mode == "fixture"
unit = "qwen4-nibbler-serve.service"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def available():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])


def active():
    return subprocess.check_output(
        ["systemctl", "--user", "show", unit, "-p", "ActiveState", "--value"], text=True
    ).strip()


def servers():
    listing = subprocess.run(["pgrep", "-af", "hyperpan|nibbler"], text=True, capture_output=True)
    pids = []
    for row in listing.stdout.splitlines():
        pid = row.split(" ", 1)[0]
        try:
            exe = Path(os.readlink("/proc/" + pid + "/exe")).name
        except OSError:
            continue
        if exe.startswith(("hyperpan", "nibbler", "glimmer_")):
            pids.append((pid, exe))
    return pids


def preflight():
    index = json.loads((a.model / "model.safetensors.index.json").read_text())
    files = set(index["weight_map"].values())
    partial = list((a.model / ".cache/huggingface/download").rglob("*.incomplete"))
    print("shards", sorted(files), "partial", len(partial), flush=True)
    check(
        len(files) == 5 and not partial and all((a.model / f).is_file() for f in files),
        "Download not complete",
    )
    check((a.model / "tokenizer.json").is_file(), "Missing tokenizer")
    subprocess.run([a.bin / "glimmer_verify", a.model], check=True)
    print("Qwen4", active(), "servers", servers(), "MemAvailable_kB", available(), flush=True)
    check(
        active() == "inactive" and not servers() and available() > 80 * 1024**2,
        "Exclusive GPU conditions not satisfied",
    )
    with socket.socket() as s:
        check(s.connect_ex(("127.0.0.1", 8000)) != 0, "Port 8000 is active")


@contextlib.contextmanager
def run(exe, args):
    if not cpu:
        preflight()
    env = dict(os.environ)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    suffix = ".jsonl" if a.mode in ("fp8", "bf16", "sequential") else ".txt"
    with (a.logs / (a.mode + ".log")).open("w") as log, (a.logs / (a.mode + suffix)).open("w") as output:
        proc = subprocess.Popen([a.bin / exe, *args], env=env, stderr=log, stdout=output)
        stop = threading.Event()
        problems = []

        def monitor():
            try:
                with (a.logs / (a.mode + "-memory.jsonl")).open("w") as metrics:
                    tick = 0
                    while not stop.is_set() and proc.poll() is None:
                        try:
                            data = Path(f"/proc/{proc.pid}/status").read_text()
                        except FileNotFoundError:
                            break
                        if "VmSwap:" not in data:
                            stop.wait(0.01)
                            continue
                        swap = int(data.split("VmSwap:")[1].split()[0])
                        rss = int(data.split("VmRSS:")[1].split()[0])
                        free = available()
                        metrics.write(
                            json.dumps(
                                dict(
                                    time=time.time(),
                                    pid=proc.pid,
                                    swap_kb=swap,
                                    rss_kb=rss,
                                    available_kb=free,
                                )
                            )
                            + "\n"
                        )
                        metrics.flush()
                        if (
                            swap
                            or free < 8 * 1024**2
                            or (not cpu and tick % 10 == 0 and active() != "inactive")
                        ):
                            raise RuntimeError("Unsafe memory or service state")
                        tick += 1
                        stop.wait(0.2)
            except Exception as e:
                problems.append(str(e))
                proc.terminate()

        worker = threading.Thread(target=monitor)
        worker.start()
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                problems.append("Process did not exit cleanly")
            stop.set()
            worker.join()
            print(
                "exit",
                proc.returncode,
                "pid",
                proc.pid,
                "servers",
                servers(),
                "MemAvailable_kB",
                available(),
                flush=True,
            )
            check(not problems, str(problems))
            check(proc.returncode == 0, f"{exe} exit {proc.returncode}")


def http():
    port = 18888 if cpu else 8888
    with socket.socket() as s:
        check(s.connect_ex(("127.0.0.1", port)) != 0, "Port in use")
    base = f"http://127.0.0.1:{port}"
    logdir = a.logs / a.mode
    logdir.mkdir(exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(name, path, body=None, status=200):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            response = opener.open(req, timeout=120)
        except urllib.error.HTTPError as e:
            response = e
        with response:
            raw = response.read()
        (logdir / (name + ".txt")).write_bytes(raw)
        print(
            json.dumps(dict(name=name, code=response.status, seconds=time.monotonic() - t0, bytes=len(raw))),
            flush=True,
        )
        check(status == response.status, name + " HTTP failure")
        if path == "/metrics":
            return raw.decode()
        if body and body.get("stream"):
            values = [line[6:] for line in raw.decode().splitlines() if line.startswith("data: ")]
            if path != "/v1/messages":
                check(values.pop() == "[DONE]", "Missing SSE terminator")
            return [json.loads(item) for item in values]
        return json.loads(raw)

    def chat(q, **extra):
        return dict(
            model="Muse-Glimmer-1.5",
            messages=[dict(role="user", content=q)],
            temperature=0,
            max_tokens=256,
            **extra,
        )

    native = a.mode == "native"
    context, slots = (1048576, 1) if native else (8192, 2)
    start = time.monotonic()
    with run(
        "glimmer_http_fixture" if cpu else "hyperpan-glimmer",
        [
            "--model-dir",
            a.model,
            "--port",
            str(port),
            "--ctx",
            str(context),
            "--slots",
            str(slots),
            "--kv-gib",
            "8",
        ],
    ) as proc:
        while time.monotonic() - start < 180:
            check(proc.poll() is None, "Server failed")
            try:
                if call("health", "/health")["status"] == "ok":
                    break
            except urllib.error.URLError:
                time.sleep(0.15)
        else:
            raise RuntimeError("Startup timeout")
        print("ready_s", time.monotonic() - start, flush=True)
        check(call("models", "/v1/models")["data"][0]["id"] == "Muse-Glimmer-1.5", "Alias")
        check(call("props", "/props")["max_context"] == context, "Context")
        check(len(call("slots", "/slots")) == slots, "Slots")
        path = "/v1/chat/completions"
        math = chat(
            "What is 6 times 7? Answer with just the integer.", reasoning_effort="low", cache_salt="math"
        )
        result = call("math", path, math)["choices"][0]["message"]
        check("42" in result["content"] and result["reasoning_content"], "Math or reasoning")
        for k, question in [
            ("prose", "In one sentence, explain the color of the daytime sky."),
            ("code", "Write a Python function named square that returns the square of its argument."),
        ]:
            result = call(k, path, chat(question, reasoning_effort="none"))["choices"][0]["message"]
            check(result["content"] and not result.get("reasoning_content"), "Visible response")
            if k == "code" and not cpu:
                check("def square" in result["content"], "Code response")
        req = chat(
            "What is 6 times 7? Answer with the integer.",
            reasoning_effort="none",
            stream=True,
            stream_options={"include_usage": True},
            cache_prompt=True,
            cache_salt="A",
            logprobs=True,
            top_logprobs=2,
        )
        for i, salt in enumerate(["A", "A", "B"]):
            req["cache_salt"] = salt
            stream = call(f"stream-{i}", path, req)
            check(
                any(c["choices"][0].get("logprobs") for c in stream if c["choices"]), "Missing SSE logprobs"
            )
            check(
                "42" in "".join(c["choices"][0]["delta"].get("content", "") for c in stream if c["choices"]),
                "SSE content",
            )
            cached = stream[-1]["usage"]["prompt_tokens_details"]["cached_tokens"]
            check(bool(cached) == (i == 1), "Cache isolation")
        raw = dict(
            model=req["model"],
            prompt="The capital of France is",
            max_tokens=8,
            temperature=0.7,
            top_p=0.9,
            top_k=10,
            seed=42,
            cache_prompt=False,
            logprobs=2,
        )
        r1 = call("completion", "/v1/completions", raw)["choices"][0]
        r2 = call("repeat", "/v1/completions", raw)["choices"][0]
        check(r1["text"] and r1 == r2 and r1["logprobs"]["tokens"], "Seeded completion")
        if cpu:
            through = dict(raw, prompt="eot_fixture", temperature=0, logprobs=False)
            text = call("raw-through-eot", "/v1/completions", through)["choices"][0]["text"]
            check(text == "hello<|eot|>world", "Unexpected raw EOT stop")
            stopped = dict(through, stop_token_ids=[200008])
            text = call("raw-stop-eot", "/v1/completions", stopped)["choices"][0]["text"]
            check(text == "hello", "Requested EOT ignored")
            call("invalid-stop-id", "/v1/completions", dict(through, stop_token_ids=[-1]), 400)
        spec = dict(
            name="weather",
            description="Look up current weather for one city",
            parameters=dict(type="object", properties={"city": {"type": "string"}}, required=["city"]),
        )
        tools = [dict(type="function", function=spec)]
        q = (
            "weather_fixture"
            if cpu
            else "Use the weather tool now to get the current weather in Paris, France. Call it, do not guess."
        )
        request = chat(q, tools=tools, reasoning_effort="low")
        result = call("tools", path, request)["choices"][0]
        calls = result["message"]["tool_calls"]
        check(
            calls
            and result["finish_reason"] == "tool_calls"
            and calls[0]["function"]["name"] == "weather"
            and "paris" in json.loads(calls[0]["function"]["arguments"])["city"].lower(),
            "Tool call",
        )
        if cpu:
            check(len(calls) == 2 and "Tokyo" in calls[1]["function"]["arguments"], "Parallel calls")
        anthropic = chat("What is 6 times 7? Reply with the number.", thinking={"type": "disabled"})
        msg = call("messages", "/v1/messages", anthropic)
        check(msg["type"] == "message" and any("42" in b.get("text", "") for b in msg["content"]), "Messages")
        frames = call("messages-stream", "/v1/messages", dict(anthropic, stream=True))
        check(
            frames[0]["type"] == "message_start" and frames[-1]["type"] == "message_stop", "Messages stream"
        )
        msg = call(
            "anthropic-tools",
            "/v1/messages",
            chat(
                q,
                tools=[
                    dict(name=spec["name"], description=spec["description"], input_schema=spec["parameters"])
                ],
                output_config={"effort": "low"},
            ),
        )
        check(
            any(x["type"] == "tool_use" and x["name"] == "weather" for x in msg["content"]), "Anthropic tools"
        )
        if cpu:
            for i, bad in enumerate(
                [
                    dict(cache_prompt=1),
                    dict(cache_prompt="false"),
                    dict(reasoning_effort=8),
                    dict(stop=[1]),
                    dict(messages=[dict(role="user", content=1)]),
                    dict(messages=[dict(role="user", content=[dict(type="text", text=3)])]),
                ]
            ):
                call(f"bad-{i}", path, dict(math, **bad), 400)
            for i in range(2):
                r = call(f"null-{i}", path, dict(math, cache_salt="new", cache_prompt=None, logprobs=True))
                check(bool(r["usage"]["prompt_tokens_details"]["cached_tokens"]) == bool(i), "null cache")
                visible = b"".join(bytes(z["bytes"]) for z in r["choices"][0]["logprobs"]["content"])
                check(visible.decode() == "42 ✅", "Internal token leaked")
                check(r["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2, "reasoning count")
            frames = call("tool-lp", path, dict(request, logprobs=True, stream=True))
            check(all(not x["choices"][0]["logprobs"] for x in frames), "hidden tool logprobs")
            for i, opt in enumerate(
                [
                    dict(),
                    dict(tools=tools, tool_choice="none"),
                    dict(tools=tools, tool_choice={"type": "none"}),
                ]
            ):
                result = call(f"unknown-{i}", path, chat(q, **opt))
                check("tool_calls" not in result["choices"][0]["message"], "Undeclared call")
            namespaced = [dict(type="namespace", name="ns", tools=tools)]
            result = call(
                "namespace",
                path,
                chat(
                    "forced_fixture",
                    tools=namespaced,
                    tool_choice=dict(type="function", function=dict(name="ns.weather")),
                ),
            )
            check(
                result["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ns.weather",
                "forced tool",
            )
            message = "/v1/messages"
            result = call(
                "forced",
                message,
                chat(
                    "forced_fixture",
                    tools=[dict(name="weather", input_schema=spec["parameters"])],
                    tool_choice=dict(type="tool", name="weather"),
                ),
            )
            check(result["content"][0]["type"] == "tool_use", "Anthropic forced")
            result = call(
                "flat",
                message,
                chat(
                    "schema_fixture",
                    thinking=dict(type="disabled"),
                    output_config=dict(format=dict(type="json_schema", schema=dict(type="object"))),
                ),
            )
            check(result["content"][0]["text"] == "schema", "Flat schema")
            result = call("stop", path, chat("stop", stop=[" ✅", "ignored"], logprobs=True))
            check(result["choices"][0]["message"]["content"] == "42", "Stop suffix")
            result = call("messages-stop", message, dict(anthropic, stop_sequences=["2 ✅"]))
            check(
                result["stop_reason"] == "stop_sequence" and result["stop_sequence"] == "2 ✅",
                "Anthropic stop",
            )
            for i, route in enumerate([path, message]):
                data = dict(chat("error_fixture"), stream=True, max_tokens=1024, cache_prompt=False)
                req = urllib.request.Request(
                    base + route, json.dumps(data).encode(), {"Content-Type": "application/json"}
                )
                import http.client

                try:
                    with opener.open(req, timeout=15) as r:
                        r.read()
                    raise RuntimeError("SSE error got clean EOF")
                except http.client.IncompleteRead as e:
                    (logdir / f"failed-{i}.txt").write_bytes(e.partial)
                    check(b"event: error" in e.partial and b"[DONE]" not in e.partial, "Missing SSE error")
            call("header", path, dict(data, stream=False), 500)
        if native:
            schema = dict(
                type="object",
                properties={"answer": {"type": "integer"}},
                required=["answer"],
                additionalProperties=False,
            )
            question = chat(
                "What is six times seven? Reply as a JSON object with the integer field answer.",
                reasoning_effort="none",
                response_format=dict(type="json_schema", json_schema=dict(name="result", schema=schema)),
            )
            answer = call("schema", path, question)["choices"][0]["message"]["content"]
            check(json.loads(answer) == {"answer": 42}, "JSON schema prompt")
            parallel = chat(
                "Use the weather function twice in parallel, once for Paris and once for Tokyo. "
                "Emit both function calls now, without waiting for results.",
                tools=tools,
                reasoning_effort="low",
                stream=True,
                stream_options={"include_usage": True},
            )
            stream = call("parallel", path, parallel)
            calls = [
                tc
                for frame in stream
                for choice in frame["choices"]
                for tc in choice["delta"].get("tool_calls", [])
            ]
            check(len(calls) == 2 and [t["index"] for t in calls] == [0, 1], "Parallel tool stream")
            history = parallel["messages"] + [dict(role="assistant", content=None, tool_calls=calls)]
            found = set()
            for tc in calls:
                city = json.loads(tc["function"]["arguments"])["city"].split(",")[0]
                found.add(city)
                result = "17 C" if city == "Paris" else "23 C"
                history.append(dict(role="tool", tool_call_id=tc["id"], content=result))
            check(found == {"Paris", "Tokyo"}, "Parallel arguments")
            follow = dict(parallel, messages=history, stream=False, reasoning_effort="none")
            final = call("tool-results", path, follow)["choices"][0]["message"]["content"]
            check("17" in final and "23" in final, "Multi-turn tool result")
        call("invalid", path, chat("test", reasoning_effort="unsupported"), 400)
        check("glimmer_completion_tokens_total" in call("metrics", "/metrics"), "Metrics")
        if cpu:
            nested = chat("short", chat_template_kwargs={"enable_thinking": False})
            check(
                "reasoning_content" not in call("nested-thinking", path, nested)["choices"][0]["message"],
                "Nested thinking flag",
            )
            call("bad-thinking", path, chat("bad", chat_template_kwargs={"enable_thinking": 1}), 400)
            payload = json.dumps(chat("shutdown_fixture", stream=True, cache_prompt=False)).encode()
            req = urllib.request.Request(base + path, payload, {"Content-Type": "application/json"})
            with opener.open(req, timeout=15) as response:
                check(b"assistant" in response.readline(), "Missing initial role")
                proc.terminate()
                try:
                    response.read()
                    raise RuntimeError("Clean SSE EOF during shutdown")
                except http.client.IncompleteRead as e:
                    (logdir / "shutdown.txt").write_bytes(e.partial)
                    check(b"event: error" in e.partial and b"[DONE]" not in e.partial, "Shutdown SSE error")
            proc.wait(timeout=15)
        print("HTTP checks passed", flush=True)


def interrupted(*_):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, interrupted)
if cpu or a.mode in ("smoke", "native"):
    http()
elif a.mode == "kernels":
    with run("glimmer_kernels", []) as p:
        p.wait(timeout=120)
else:
    with run("glimmer_model", [a.model, a.logs, a.mode]) as p:
        p.wait(timeout=2400)
