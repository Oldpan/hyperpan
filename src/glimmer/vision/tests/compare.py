"""Check native, DFlash-2 and independently projected rows through the same target."""
import hashlib
import json
import sys
from pathlib import Path


def compare(path, other):
    a, b = path.read_bytes(), other.read_bytes()
    if not a or a != b:
        raise AssertionError(f"Different or empty outputs: {path} vs {other}")
    return hashlib.sha256(a).hexdigest()


cases, target, draft, reference = map(Path, sys.argv[1:])
for item in json.loads(cases.read_text()):
    name = item["name"]
    for suffix in ("bf16", "prompt.i32", "logits.f32", "tokens.i32"):
        path = f"{name}.{suffix}"
        digest = compare(target / path, draft / path)
        other = f"{name}.ref.bf16" if suffix == "bf16" else path
        compare(target / path, reference / other)
        print(name, suffix, (target / path).stat().st_size, digest)
