"""Check every RGB patch value against Pillow and exercise sparse loader failures."""
import base64
import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def fixture(out):
    im = Image.new("RGB", (560, 336), "white")
    draw = ImageDraw.Draw(im)
    draw.text((280, 70), "SPARK 742", fill="black", anchor="mm",
              font=ImageFont.truetype("DejaVuSans-Bold.ttf", 74))
    for x in (24, 136, 248):
        draw.ellipse((x, 170, x + 92, 262), fill="#ef1724")
    draw.rectangle((390, 166, 490, 266), fill="#1254ed")
    im.save(out / "ocr.png")


def grid(h, w, budget):
    nh, nw = h / 28, w / 28
    if nh * nw > budget:
        ratio = nw / nh
        nh = math.sqrt(budget / ratio)
        nw = nh * ratio
    pairs = [(y, x) for y in (math.floor(nh), math.ceil(nh))
             for x in (math.floor(nw), math.ceil(nw)) if 0 < x * y <= budget]
    if pairs:
        nh, nw = min(pairs, key=lambda pair: abs(pair[0] / pair[1] - h / w))
    return 2 * min(budget, max(1, round(nh))), 2 * min(budget, max(1, round(nw)))


def patches(im, budget):
    h, w = grid(im.height, im.width, budget)
    rgb = im.convert("RGB").resize((w * 14, h * 14), Image.Resampling.LANCZOS)
    x = (np.array(rgb, dtype=np.float32) / 255 - 0.5) / 0.5
    rows = x.reshape(h, 14, w, 14, 3).transpose(0, 2, 4, 1, 3).reshape(h * w, -1)
    return (h, w), np.tile(rows, (1, 2))


def media(exe, out):
    fixture(out)
    rng = np.random.default_rng(121)
    count = 0
    for h, w, budget in [(1, 1, 1), (177, 53, 15), (107, 155, 12), (512, 512, 4096),
                          (1, 4096, 64), (800, 1280, 4096), (1024, 1999, 128)]:
        im = Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))
        for fmt in (["GIF", "BMP", "JPEG", "PNG"] if h == 107 else ["PNG"]):
            stream = io.BytesIO()
            im.save(stream, format=fmt)
            raw = stream.getvalue()
            dims, expected = patches(Image.open(io.BytesIO(raw)), budget)
            for mode in ("url", "bytes"):
                payload = b"data:image/test;base64," + base64.b64encode(raw) if mode == "url" else raw
                path = out / "test-pixels.f32"
                a, b, digest = subprocess.check_output([exe, mode, str(budget), path], input=payload).split()
                assert (int(a), int(b)) == dims
                assert digest.decode() == hashlib.sha256(raw).hexdigest()
                actual = np.fromfile(path, np.float32).reshape(expected.shape)
                diff = abs(actual - expected)
                print(fmt, mode, h, w, budget, dims, "values", diff.size, "max_abs", diff.max())
                # libjpeg and stb use different IDCT / chroma interpolation rounding.
                if fmt == "JPEG":
                    assert diff.mean() < .01 and diff.max() < .05
                else:
                    np.testing.assert_array_equal(actual, expected)
                count += 1
    path.unlink()
    print(count, "image cases passed")


def loader(exe, model, tmp):
    subprocess.run([exe, model], check=True)
    name = "model-00005-of-00005.safetensors"
    for path in model.glob("*.json"):
        (tmp / path.name).symlink_to(path)
    for path in model.glob("*.safetensors"):
        if path.name != name:
            (tmp / path.name).symlink_to(path)
    with (model / name).open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
        scalars = f.read(200)

    def check(label):
        result = subprocess.run([exe, tmp], capture_output=True, text=True)
        assert result.returncode == 1, (label, result.returncode)
        print(label, "rejected", result.stderr.splitlines()[-1])

    def write(values):
        data = json.dumps(values, separators=(",", ":")).encode()
        with (tmp / name).open("wb") as f:
            f.write(struct.pack("<Q", length) + data.ljust(length) + scalars)
            f.truncate((model / name).stat().st_size)

    write(header)
    subprocess.run([exe, tmp], check=True)
    scale = header["model.vision_tower.layers.0.attn.q_proj.weight_scale_inv"]
    scale["dtype"] = "F8_E8M0"
    write(header)
    subprocess.run([exe, tmp], check=True)
    scale["dtype"] = "U8"
    print("Explicit F8_E8M0 scale accepted")
    for key, val in [("shape", [768, 3072]), ("dtype", "U8"), ("data_offsets", [0, 10**10])]:
        target = header["model.vision_tower.layers.0.attn.q_proj.weight"]
        old, target[key] = target[key], val
        write(header)
        check(key)
        target[key] = old
    write(header)
    with (tmp / name).open("r+b") as f:
        f.seek(length + 8)
        f.write(struct.pack("<f", float("nan")))
    check("nonfinite scale")
    write(header)
    # Exercise the same 50-layer schema exported as BF16, using a sparse
    # payload. Never open a linked model file for writing.
    index_name = "model.safetensors.index.json"
    index = json.loads((model / index_name).read_text())
    bf, offset = {}, 0
    for tensor, spec in header.items():
        if tensor == "__metadata__":
            continue
        if ".weight_scale" in tensor:
            del index["weight_map"][tensor]
            continue
        shape = list(spec["shape"])
        if spec["dtype"] == "U8":
            shape[1] *= 2
        end = offset + 2 * math.prod(shape)
        bf[tensor] = dict(dtype="BF16", shape=shape, data_offsets=[offset, end])
        offset = end
    assert len(bf) == 809
    original = (tmp / index_name).read_bytes()
    (tmp / index_name).unlink()
    bf_bytes = json.dumps(bf).encode()
    bf_bytes += b" " * (-len(bf_bytes) % 8)
    with (tmp / name).open("wb") as f:
        f.write(struct.pack("<Q", len(bf_bytes)) + bf_bytes)
        f.truncate(8 + len(bf_bytes) + offset)
    index["metadata"]["total_size"] = sum(p.stat().st_size for p in tmp.glob("*.safetensors"))
    (tmp / index_name).write_text(json.dumps(index))
    subprocess.run([exe, tmp], check=True)
    print("BF16-only schema validated")
    (tmp / index_name).write_bytes(original)
    write(header)
    (tmp / "config.json").unlink()
    for key, val in [("image_token_id", 1), ("projector_hidden_size", 1),
                     ("num_attention_heads", 8), ("use_ij_pos_encoding", False), ("layer_types", [])]:
        cfg = json.loads((model / "config.json").read_text())
        obj = cfg if key in cfg else cfg["vision_config"]
        obj[key] = val
        (tmp / "config.json").write_text(json.dumps(cfg))
        check(key)


if __name__ == "__main__":
    exe, model, logs = map(Path, sys.argv[1:])
    subprocess.run([exe], check=True)
    media(exe, logs)
    with tempfile.TemporaryDirectory(dir=logs) as directory:
        loader(exe, model, Path(directory))
