"""Independent PyTorch reference for the published mixed-precision fifth shard.

Pillow supplies all pixels. No native patches, metadata, hidden states,
projection kernels or generated outputs are inputs to the reference.
"""
import argparse
import json
import math
import mmap
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from media_test import patches
import ordered


class Reference:
    def __init__(self, model, dense=False, sdpa=False):
        self.dense = dense or sdpa
        self.sdpa = sdpa
        cfg = json.loads((model / "config.json").read_text())
        self.v = cfg["vision_config"]
        self.eps = cfg["text_config"]["rms_norm_eps"]
        with (model / "model-00005-of-00005.safetensors").open("rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
            size, = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(size))
            self.base = size + 8
        self.fp4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")

    def get(self, key):
        meta = self.header["model." + key]
        dtype = {"F32": torch.float32, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn,
                 "U8": torch.uint8}[meta["dtype"]]
        return torch.frombuffer(self.data, dtype=dtype, count=math.prod(meta["shape"]),
                                offset=self.base + meta["data_offsets"][0]).view(meta["shape"]).cuda()

    def weight(self, key):
        w = self.get(key + ".weight")
        if w.dtype == torch.float8_e4m3fn:
            factor = torch.exp2(self.get(key + ".weight_scale_inv").float() - 127)
            return (w.float() * factor.repeat_interleave(32, dim=1)).bfloat16()
        if w.dtype == torch.uint8:
            codes = torch.stack((w & 15, w >> 4), dim=-1).flatten(1)
            factor = self.get(key + ".weight_scale").float() * self.get(key + ".weight_scale_2")
            return (self.fp4[codes.long()] * factor.repeat_interleave(16, dim=1)).bfloat16()
        return w

    def norm(self, x, key):
        if not self.dense:
            return ordered.layer_norm(x, self.get(key + ".weight"), self.get(key + ".bias"), self.v["layer_norm_eps"])
        return F.layer_norm(x.float(), (x.size(-1),), self.get(key + ".weight").float(),
                            self.get(key + ".bias").float(), self.v["layer_norm_eps"]).bfloat16()

    def linear(self, x, key, *, residual=None, bias=True, gelu=False):
        a = F.linear(x, self.weight(key)).float()
        if residual is not None:
            a = a + residual.float()
        if bias:
            a = a + self.get(key + ".bias").float()
        if gelu:
            a = .5 * a * torch.special.erfc(-a * (1 / math.sqrt(2)))
        return a.bfloat16()

    def attn(self, q, k, v, segments):
        if self.sdpa:
            outputs = []
            for block in zip(q.split(segments), k.split(segments), v.split(segments)):
                args = [a.transpose(0, 1).unsqueeze(0) for a in block]
                outputs.append(F.scaled_dot_product_attention(*args)[0].transpose(0, 1))
            return torch.cat(outputs).flatten(1)
        # FP32 dense noncausal attention, split by query for peak memory.
        outputs = []
        for qa, ka, va in zip(q.split(segments), k.split(segments), v.split(segments)):
            kt = ka.float().permute(1, 2, 0)
            vt = va.float().transpose(0, 1)
            for chunk in qa.split(512):
                score = (chunk.float().transpose(0, 1) @ kt) / math.sqrt(q.shape[-1])
                outputs.append((score.softmax(-1) @ vt).transpose(0, 1).bfloat16())
        return torch.cat(outputs).flatten(1)

    def encode(self, path):
        (gh, gw), pixels = patches(Image.open(path), 4096)
        x = torch.from_numpy(pixels).cuda()
        root = "vision_tower."
        patch = root + "patch_embedder."
        weight = self.weight(patch + "patch_embedding").float()
        table = self.weight(patch + "position_embedding_table").float().view(32, 32, -1)
        # align_corners=False, half-pixel centers, zero outside the table.
        y, z = torch.meshgrid(torch.arange(gh, device="cuda"), torch.arange(gw, device="cuda"), indexing="ij")
        if self.dense:
            grid = torch.stack(((z + .5) * (2 / gw) - 1, (y + .5) * (2 / gh) - 1), -1)
            pos = F.grid_sample(table.permute(2, 0, 1)[None], grid[None], align_corners=False,
                                padding_mode="zeros", mode="bilinear")
            x = (F.linear(x, weight) + pos[0].flatten(1).T).bfloat16()
        else:
            x = ordered.stem(x, weight, table, gh, gw)
        x = self.norm(x, root + "ln_pre")
        key = ((y // 32) * gw + z // 32).flatten()
        perm = key.argsort(stable=True)
        segments = key.unique(return_counts=True)[1].tolist()
        x = x[perm]
        xy = torch.stack([z, y], -1).reshape(-1, 2)[perm].double() + 1
        freq = self.v["rope_parameters"]["rope_theta"] ** (-torch.arange(24, device="cuda").double() / 24.)
        phase = (xy[..., None] * freq).reshape(-1, 1, 48)
        cosine, sine = phase.cos().float(), phase.sin().float()

        def rotate(a):
            l, r = a.float().view(-1, 16, 96).chunk(2, -1)
            return torch.cat((l * cosine - r * sine, r * cosine + l * sine), -1).bfloat16()

        for i, kind in enumerate(self.v["layer_types"]):
            p = f"{root}layers.{i}."
            norm = self.norm(x, p + "norm1")
            q, k, v = [self.linear(norm, p + f"attn.{j}_proj") for j in "qkv"]
            fn = self.attn if self.dense else ordered.attention
            att = fn(rotate(q), rotate(k), v.view(-1, 16, 96),
                     [gh * gw] if kind == "full_attention" else segments)
            x = self.linear(att, p + "attn.proj", residual=x)
            h = self.linear(self.norm(x, p + "norm2"), p + "mlp.fc1", gelu=True)
            x = self.linear(h, p + "mlp.fc2", residual=x)
        x = self.norm(x[perm.argsort()], root + "ln_post")
        x = x.view(gh // 2, 2, gw // 2, 2, -1).permute(0, 2, 4, 1, 3).reshape(-1, 6144)
        for key in ("vision_adapter.fc1", "vision_adapter.fc2"):
            x = self.linear(x, key, bias=False, gelu=True)
        x = self.linear(x, "vision_projection", bias=False).float()
        if self.dense:
            return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)).bfloat16()
        n = torch.full((), float(x.size(-1)), device=x.device)
        denom = torch.sqrt(ordered.reduce(x.square()) / n + self.eps)
        return (x * (torch.ones_like(denom) / denom)).bfloat16()


def compare(native, expected):
    def floats(file):
        return torch.from_numpy(np.fromfile(file, np.uint16)).view(torch.bfloat16).double().reshape(-1, 6656)

    a, b = floats(native), floats(expected)
    assert a.shape == b.shape
    delta = a - b
    return dict(cosine=F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
                min_row_cos=F.cosine_similarity(a, b, dim=1).min().item(),
                max_abs=delta.abs().max().item(), rmse=delta.square().mean().sqrt().item(),
                unequal=int((a != b).sum()), values=a.numel())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for arg in ("model", "cases", "native", "reference"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--dense", action="store_true", help="Use stock dense FP32 reduction order")
    parser.add_argument("--sdpa", action="store_true", help="Use stock PyTorch BF16 SDPA and reductions")
    opts = parser.parse_args()
    opts.reference.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    ref = Reference(opts.model, opts.dense, opts.sdpa)
    for job in json.loads(opts.cases.read_text()):
        name = job["name"]
        start = time.perf_counter()
        result = ref.encode(job["image"]).cpu()
        seconds = time.perf_counter() - start
        dest = opts.reference / f"{name}.ref.bf16"
        result.view(torch.int16).numpy().tofile(dest)
        stats = compare(opts.native / f"{name}.bf16", dest)
        print(json.dumps(dict(name=name, seconds=seconds, **stats)), flush=True)
        # Different reduction orders amplify BF16 rounding over 50 residual layers.
        assert math.isfinite(stats["rmse"]) and stats["cosine"] >= 0.99, stats


if __name__ == "__main__":
    main()
