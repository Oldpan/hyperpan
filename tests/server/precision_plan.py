"""Check Qwen4 precision options against the server's actual memory plan.

Run with python3 -I tests/server/precision_plan.py /path/to/hyperpan /path/to/models
on a machine with the CUDA driver. No weights are uploaded and no server is started.
"""
import json
import os
import subprocess
import sys


def check(run):
    def plan(*flags, **variables):
        code, output = run(flags, variables)
        assert code == 0, (flags, output)
        data = json.loads(output)
        assert data["ok"], data["error"]
        return data["need"]

    for bits in ("0", "3", "4x", "6", "16"):
        code, output = run(("--ngram-bits", bits), {})
        assert code == 2 and "--ngram-bits" in output, (bits, output)
    for bits in ("5", "4"):
        code, output = run(("--ngram-ssd", "--ngram-bits", bits), {})
        assert code == 2 and "--ngram-ssd" in output, (bits, output)
    plan("--ngram-ssd", "--ngram-bits", "8")
    default = plan()
    explicit = plan("--ngram-bits", "8", "--no-head3", HYPERPAN_NGRAM_BITS="4", HYPERPAN_HEAD3="1")
    for field in ("pinnedTables", "deviceEngine"):
        assert explicit[field] == default[field], field
    on_device = plan("--tables-gpu")
    for bits, stride in (("5", 84), ("4", 72)):
        expected = 160003584 * (128 - stride)
        pinned = plan("--ngram-bits", bits)
        gpu = plan("--tables-gpu", HYPERPAN_NGRAM_BITS=bits)
        assert default["pinnedTables"] - pinned["pinnedTables"] == expected, bits
        assert on_device["deviceTables"] - gpu["deviceTables"] == expected, bits
        print(bits, "bits save", expected, "bytes on host or device")
    head = plan("--head3", HYPERPAN_HEAD3="0")
    assert head["deviceEngine"] == plan(HYPERPAN_HEAD3="1")["deviceEngine"]
    saved = default["deviceEngine"] - head["deviceEngine"]
    assert saved == 248320 * 2048 * 5 // 32, saved
    print("3-bit screen saves", saved, "device bytes")


def command(binary, models, flags):
    return [binary, "--plan", "--models", models, "--host", "127.0.0.1", "--ctx", "16384",
            "--slots", "2", "--snapshots", "8", "--kv-gib", "4", "--kv8", *flags]


if __name__ == "__main__":
    exe, root = sys.argv[1:]
    env = {k: v for k, v in os.environ.items() if not k.startswith("HYPERPAN_")}

    def invoke(flags, variables):
        proc = subprocess.run(command(exe, root, flags), env={**env, **variables}, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        return proc.returncode, proc.stdout

    check(invoke)
