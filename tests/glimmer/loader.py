"""Validate metadata and error paths with tiny synthetic data in sparse files, CPU only."""

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path


def spec(name):
    if not name.startswith(("model.language_model.", "lm_head.")):
        return "U8", [1]
    if "norm" in name:
        return "BF16", [6656]
    kind = name.split(".")[-1]
    if kind in ("weight_scale_2", "input_scale"):
        return "F32", [] if ".mlp." in name else [1]
    n, k = 4096, 6656
    if "lm_head" in name or "embed_tokens" in name:
        n = 202048
    elif "mlp.down_proj" in name:
        n, k = 6656, 19968
    elif ".mlp." in name:
        n = 19968
    elif ".k_proj" in name or ".v_proj" in name:
        n = 256
    elif ".o_proj" in name:
        n, k = 6656, 4096
    return ("U8", [n, k // 2]) if kind == "weight" else ("F8_E4M3", [n, k // 16])


def fixture(model, root):
    for path in ("config.json", "hf_quant_config.json"):
        shutil.copyfile(model / path, root / path)
    index = "model.safetensors.index.json"
    data = json.loads((model / index).read_text())
    table = data["weight_map"]
    payload = on_disk = 0
    for fname in sorted(set(table.values())):
        header = {}
        position = 0
        for name in sorted(key for key, value in table.items() if value == fname):
            dtype, shape = spec(name)
            nbytes = math.prod(shape) * {"U8": 1, "F32": 4, "F8_E4M3": 1, "BF16": 2}[dtype]
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[position, position + nbytes])
            position += nbytes
        body = json.dumps(header).encode()
        body += b" " * (-len(body) % 8)
        with (root / fname).open("wb") as f:
            f.write(struct.pack("<Q", len(body)) + body)
            f.truncate(8 + len(body) + position)
            for t in header.values():
                if t["dtype"] == "F32":
                    f.seek(8 + len(body) + t["data_offsets"][0])
                    f.write(struct.pack("<f", 1.0))
        payload += position
        on_disk += 8 + len(body) + position
    return data, payload, on_disk


def run(exe, model, root):
    data, payload, disk = fixture(model, root)
    index = root / "model.safetensors.index.json"

    def verify(label, valid):
        result = subprocess.run(
            [exe, root], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True
        )
        print(label, result.returncode, result.stderr.strip().splitlines()[-1])
        if (result.returncode == 0) != valid:
            raise RuntimeError(result.stderr)

    for label, n, valid in [
        ("disk total", disk, True),
        ("payload total", payload, True),
        ("bad total", disk + 1, False),
    ]:
        data["metadata"]["total_size"] = n
        index.write_text(json.dumps(data))
        verify(label, valid)
    data["metadata"]["total_size"] = disk
    index.write_text(json.dumps(data))
    last = root / sorted(set(data["weight_map"].values()))[-1]
    with last.open("r+b") as f:
        f.truncate(last.stat().st_size - 1)
    verify("truncated shard", False)
    last.unlink()
    verify("missing shard", False)
    data["weight_map"]["lm_head.weight"] = "../bad.safetensors"
    index.write_text(json.dumps(data))
    verify("unexpected shard path", False)


def assistant(exe, model, source, root):
    for name in ("hf_quant_config.json", "model.safetensors.index.json"):
        shutil.copyfile(source / name, root / name)
    (root / "model.safetensors").symlink_to((source / "model.safetensors").resolve())
    config = json.loads((source / "config.json").read_text())

    def check(label, valid):
        (root / "config.json").write_text(json.dumps(config))
        result = subprocess.run(
            [exe, model, root], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")
        )
        print(label, result.returncode, result.stderr.strip().splitlines()[-1])
        if (result.returncode == 0) != valid:
            raise RuntimeError(result.stderr)

    check("all 153 assistant tensors", True)
    config["is_causal"] = True
    check("causal assistant", False)
    config["is_causal"] = False
    config["dflash_config"]["target_layer_ids"][1] = 12
    check("wrong assistant taps", False)
    config["dflash_config"]["target_layer_ids"][1] = 13
    index = root / "model.safetensors.index.json"
    data = json.loads(index.read_text())
    del data["weight_map"]["candidate_selector.predecessor_codebook"]
    index.write_text(json.dumps(data))
    check("incomplete selector", False)


parser = argparse.ArgumentParser()
parser.add_argument("exe", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("--drafter", type=Path)
args = parser.parse_args()
with tempfile.TemporaryDirectory(dir=args.exe.parent.parent) as root:
    run(args.exe, args.model, Path(root))
if args.drafter:
    with tempfile.TemporaryDirectory(dir=args.exe.parent.parent) as root:
        assistant(args.exe, args.model, args.drafter, Path(root))
