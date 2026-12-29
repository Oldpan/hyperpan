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


cases, target, draft, reference = map(Path, sys.argv[1:5])
sdpa = sys.argv[5:] == ["--sdpa"]
for item in json.loads(cases.read_text()):
    name = item["name"]
    for suffix in ("bf16", "prompt.i32", "logits.f32", "tokens.i32"):
        path = f"{name}.{suffix}"
        digest = compare(target / path, draft / path)
        other = f"{name}.ref.bf16" if suffix == "bf16" else path
        if not sdpa or suffix == "prompt.i32":
            compare(target / path, reference / other)
        elif suffix != "tokens.i32":
            import numpy as np

            def load(file):
                if suffix == "bf16":
                    return (np.fromfile(file, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(float)
                return np.fromfile(file, np.float32).astype(float)

            a, b = load(target / path), load(reference / other)
            cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            print(name, suffix, "SDPA cosine", cosine)
            assert cosine >= .99
        print(name, suffix, (target / path).stat().st_size, digest)
