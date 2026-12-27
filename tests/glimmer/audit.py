"""Compare ptxas verbose compiler output with the final sm_121a binary."""
import argparse
import json
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser()
for arg in ("binary", "build_log", "logs"):
    parser.add_argument(arg, type=Path)
args = parser.parse_args()
args.logs.mkdir(exist_ok=True, parents=True)


def dump(kind, name):
    data = subprocess.check_output(["cuobjdump", "--dump-"+kind, args.binary], text=True)
    (args.logs / name).write_text(data)
    assert "sm_121a" in data
    return data


resources = dump("resource-usage", "resources.txt")
sass = dump("sass", "sass.txt")
properties = {}
for match in re.finditer(r"Function properties for (tf_\w+)\n\s*(\d+) bytes stack frame, "
                         r"(\d+) bytes spill stores, (\d+) bytes spill loads\n.*?Used (\d+) registers",
                         args.build_log.read_text()):
    name, stack, stores, loads, regs = match.groups()
    properties[name] = dict(registers=int(regs), stack=int(stack), stores=int(stores), loads=int(loads))

assembly = re.split(r"Function : (\w+)", sass)
functions = dict(zip(assembly[1::2], assembly[2::2]))
binary = re.findall(r"Function (tf_\w+):\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", resources)
assert len(binary) >= 27 and set(properties) == {r[0] for r in binary}
for name, regs, stack, smem, local in binary:
    p = properties[name]
    assert p["registers"] == int(regs) and p["stack"] == int(stack), name
    p.update(shared=int(smem), local=int(local), local_ops=len(re.findall(r"\b(?:LDL|STL)\b",functions[name])))
    assert not any(p[k] for k in ("local", "stack", "loads", "stores", "local_ops")), name
ops = ["F2FP.F16.E2M1.UNPACK_B", "F2FP.F16.E4M3.UNPACK_B", "OMMA.SF", "UTMALDG.2D", "HMMA.16816.F32.BF16"]
counts = {op: sass.count(op) for op in ops}
assert all(counts.values())
(args.logs / "audit.json").write_text(json.dumps(dict(kernels=properties, instructions=counts),indent=2))
print(f"{len(binary)} kernels verified, zero stack/local/spill traffic")
print(counts)
