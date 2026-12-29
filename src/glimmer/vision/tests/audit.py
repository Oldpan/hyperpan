"""Audit sm_121a resources, spill traffic and the entire encoded text instruction stream."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

base, candidate, log, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)


def dump(binary, prefix):
    def read(flag, suffix):
        data = subprocess.check_output(["cuobjdump", "--dump-" + flag, binary], text=True)
        (out / f"{prefix}.{suffix}").write_text(data)
        assert "sm_121a" in data
        return data

    resources = read("resource-usage", "resources")
    assembly = re.split(r"Function : (\S+)", read("sass", "sass"))
    functions = dict(zip(assembly[1::2], assembly[2::2]))
    result = {}
    for name, regs, stack, shared, local in re.findall(
        r"Function (\S+):\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", resources
    ):
        body = functions[name]
        halves = re.findall(r"/\* 0x([0-9a-fA-F]{16}) \*/", body)
        assert len(halves) == 2 * len(re.findall(r"/\*[0-9a-fA-F]+\*/", body)) > 0, name
        code = b"".join(int(h, 16).to_bytes(8, "little") for h in halves)
        result[name] = dict(registers=int(regs), stack=int(stack), local=int(local), shared=int(shared),
                            LDL=len(re.findall(r"\bLDL\b", body)), STL=len(re.findall(r"\bSTL\b", body)),
                            instructions=len(code) // 16, sha256=hashlib.sha256(code).hexdigest())
    assert result.keys() == functions.keys()
    return result


before, after = dump(base, "base"), dump(candidate, "candidate")
assert len([n for n in before if n.startswith("tf_")]) == 69
assert len(before) == 71 and before.keys() <= after.keys()
assert not re.search(r"\bwarning\b|[1-9]\d* bytes (?:stack frame|spill)", log.read_text(), re.I)
for name in before:
    assert before[name] == after[name], name
attn = (out / "candidate.sass").read_text().split("Function : tf_mg_vis_attn")[1].split("Function :")[0]
assert "HMMA.16816.F32.BF16" in attn and "LDGSTS.E.BYPASS.128" in attn
print("ViT attention HMMA", attn.count("HMMA."), "cp.async", attn.count("LDGSTS."))
for name, stack, stores, loads, regs in re.findall(
    r"Function properties for (tf_\w+)\n\s*(\d+) bytes stack frame, "
    r"(\d+) bytes spill stores, (\d+) bytes spill loads\n.*?Used (\d+) registers", log.read_text()
):
    row = after[name]
    assert row["stack"] == int(stack) and row["registers"] == int(regs)
    row.update(loads=int(loads), stores=int(stores))
for name, row in after.items():
    row["baseline"] = before.get(name, {}).get("sha256")
(out / "sass.json").write_text(json.dumps(after, indent=2))
for name, row in after.items():
    if name.startswith("tf_"):
        assert row["loads"] == row["stores"] == 0, name
    assert row["stack"] == row["local"] == row["LDL"] == row["STL"] == 0, name
    if name in before:
        assert row["baseline"] == row["sha256"], name
print("Matched all", len(before), "baseline instruction streams including 69 Glimmer kernels.")
print(len(after) - len(before), "new kernels. All", len(after), "clean.")
