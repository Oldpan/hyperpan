# Muse-Glimmer image tower on GB10

Vision is enabled by default. The OpenAI and Anthropic routes support images in user messages and tool results. Use `--no-vision` for text-only service. The `images` field on `/health` and `/props` reports the active setting.

## HTTP image inputs

| Flag | Default | Scope |
|---|---:|---|
| `--vision-max-images` | 50 | 1–64 images per request |
| `--vision-image-tokens` | 65,536 | Total per request, divided evenly with a 4,096-token per-image ceiling |
| `--vision-max-image-bytes` | 67,108,864 | Per encoded file after base64 decoding, with a fixed aggregate limit of 134,217,728 bytes |

Use a base64 data URL in `image_url.url` or the string field `input_image.image_url`. For `/v1/messages` send an `image` block with a base64 source, directly or within a `tool_result` block's content list. The renderer preserves the translated order. Both routes accept streaming. Invalid bytes, oversized inputs, disabled vision, disallowed roles and non-data URLs return HTTP 400. No network fetch or external image decoder is invoked.

```python
import base64
from pathlib import Path
import requests

data = base64.b64encode(Path("screenshot.png").read_bytes()).decode()
question = {"type": "text", "text": "What is shown in the screenshot?"}
image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}
payload = {"model": "Muse-Glimmer-1.5", "max_tokens": 128, "reasoning_effort": "none",
           "messages": [{"role": "user", "content": [image, question]}]}
r = requests.post("http://127.0.0.1:8888/v1/chat/completions", json=payload)
r.raise_for_status()
print(r.json()["choices"][0]["message"]["content"])
```

Each request decodes and packs images before queueing. Cache keys contain the SHA-256 of the original file bytes, first patch position, patch count, height and width in patches, pool and processor version. A mismatch truncates reuse before the opening marker. Slots and snapshots retain no pixels. The scheduler waits for any snapshot handoff before preparing features. Completely cached images bypass both encoding and device allocation. A cut through an image re-encodes it and injects only the missing rows. Multimodal turns skip read-ahead.

Inspect `/metrics` for `glimmer_vision_encoded_images_total`, `glimmer_vision_cached_images_total`, `glimmer_vision_encoded_tokens_total` and `glimmer_vision_feature_bytes`. The last gauge counts live feature buffers. Freed pages may remain reserved in the CUDA memory pool.

## Storage and precision

- `vision::config` accepts the fixed Muse-Glimmer 1.5 architecture. It reads the 50 attention modes from the checkpoint, including the full-attention final layer. The 32×32 window order keeps even the narrow edge windows contiguous. RoPE uses one-based column frequencies followed by one-based row frequencies.
- The published checkpoint has 1,159 vision tensors and 1,730,770,120 payload bytes. The aligned device arena uses 1,730,769,920 bytes. Fifty global FP32 scales live in the host matrix descriptors. MXFP8 and NVFP4 codes stay packed in row order. Each SM121 GEMM expands one tile at a time into BF16, uses FP32 accumulation, then rounds to BF16. The two-stage GEMM uses 128×128 tiles, asynchronous loads and a shared-memory epilogue that preserves BF16 projection rounding before bias, exact GELU or residual addition. Both adapter linears have GELU.
- Bidirectional attention uses 64-query, 64-key tiles and head dimension 96. Query warps share K and V transfers. Online softmax rescales the FP32 output once per key tile. Two BF16 terms carry the high part and rounding residual of each probability into the tensor-core product. Each window has its own list of query tiles to keep edge windows isolated.
- The loader also accepts the same tensor names with all 300 block matrices exported in BF16 and the 350 scale tensors omitted. The resulting 809-tensor schema is tested with sparse files. An actual DERISKED checkpoint needs a compatible text model and index. Its outputs have not been evaluated here.
- `--no-vision` or `Options::vision = false` skips the vision-only shard, processor and all vision device allocations. The common index is still required. The CPU verifier checks all shard extents. The vision CPU test additionally checks every expected vision name, dtype and shape.
- The tower queues temporary arena allocation and release on the inference stream. Its capacity is `rows * 33672 + tile_count * 12 + 2816` bytes with `rows = gh * gw`. The MLP area doubles as the patch input and projector output. Each active image retains `tokens * 6656 * 2` device bytes through the last prefill slice. A cached image ending at or before the cut retains none. Pure text bypasses this work.

## Media and engine API

`vision::decode` accepts up to 64 MiB by default of PNG, JPEG, BMP or GIF data. It uses the existing RGB decoder, including EXIF rotation, compositing onto white and the first GIF frame. External decoder fallback is disabled. `vision::data_url` accepts an image data URL. Both hash the original file bytes with SHA-256.

Call `vision::image_budget(count, total, cfg.image_limit)` once per request. The default total is 65,536. Each image uses at most the smaller of 4,096 tokens and the integer share of the total. TensorFold's floor/ceil aspect search uses multiples of 28. Processor version 2 uses Pillow Lanczos-3 (`resample=1`) with signed 22-bit fractional coefficients, 64-bit accumulators and RGB8 clamping after each pass. Unchanged axes bypass filtering. Normalize RGB with `(x / 255 - .5) / .5` and pack raster patches as `[gh, gw, 2, 3, 14, 14]` with a repeated frame. Spatial pooling by two is available on grids divisible by four.

Expand each rendered image marker to `200080`, one `200092` per output row, then `200081`. Pass sorted, non-overlapping absolute `VisionSpan` ranges covering only the patch IDs. The suffix starts exactly at the first uncached token. It must remain consistent with each submitted slice. A span can supply an image or a complete host BF16 projection. A fully cached span can omit both.

```cpp
auto cfg = glimmer::vision::config(model);
auto image = glimmer::vision::decode(bytes, glimmer::vision::image_budget(1, 65536, cfg.image_limit));
glimmer::VisionSpan span{first_patch_index, image.grid.tokens(), &image};
engine.prepare_vision(slot, from_pos, std::span(ids).subspan(from_pos), {&span, 1});
```

Continue with normal `Engine::prefill` slices or grouped tails. `Engine::run` takes the same spans via `RunOptions::images`. The projector output already has weightless RMS normalization. Device copies replace text embeddings before the first language layer, including any raw tap rows. Prefill completion, explicit `release_prefill(slot)`, restore and decode release feature storage. Call `release_prefill` when abandoning a partially submitted request. The engine queues transfers on its inference stream. Keep the input image or pre-projected host storage alive through prefill. A view from `vision_rows(slot)` expires at release.

## Reproduce

From the repository root, use the Glimmer build settings in [the parent README](../README.md) with a separate build directory. The image targets are excluded from the default build. The Python checks need Pillow, NumPy, DejaVu Sans Bold and a CUDA-enabled PyTorch with `torch.cuda._compile_kernel` (tested with 2.11.0+cu130).

```sh
D=build/glimmer-vision-cu130
B=$D/bin
T=src/glimmer/vision/tests
L=$(mktemp -d /tmp/glimmer-vision.XXXXXX)
M=/ai/models/llm/Muse-Glimmer-1.5-30B-NVFP4
cmake -S . -B "$D" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc
cmake --build "$D" -j8 --target hyperpan-glimmer glimmer_vision_cpu glimmer_vision_probe \
  glimmer_vision_kernels glimmer_server_cpu >"$L/build.log" 2>&1
"$B/glimmer_server_cpu" "$M"
python3 "$T/media_test.py" "$B/glimmer_vision_cpu" "$M" "$L"
python3 "$T/audit.py" build/glimmer-cu130/bin/hyperpan-glimmer "$B/hyperpan-glimmer" "$L/build.log" "$L"
```

Use a fresh build to capture both CUDA translation units for the audit. Each probe job uses one image and a short, unique filename stem. For example, save the following as `jobs.json` and replace the image path with the fixture generated above.

```json
[{"name":"ocr","image":"/path/to/ocr.png","reasoning_effort":"none",
  "messages":[{"role":"user","content":[{"type":"image"},{"type":"text","text":"Read the text and count the shapes."}]}]}]
```

Reserve the GPU exclusively for this sequence. On the 128 GB Spark, stop inference services first, check for other compute processes and monitor MemAvailable (at least 12 GiB) and each test process's VmSwap (zero). Restore the original service and check health afterwards.

```sh
"$B/glimmer_vision_kernels"
"$B/glimmer_vision_probe" "$M" - jobs.json "$L/off" cuts
"$B/glimmer_vision_probe" "$M" "$M-assistant" jobs.json "$L/on" cuts
python3 "$T/reference.py" "$M" jobs.json "$L/off" "$L/ref" --sdpa
"$B/glimmer_vision_probe" "$M" - jobs.json "$L/ref" reference
python3 "$T/compare.py" jobs.json "$L/off" "$L/on" "$L/ref" --sdpa
```

The independent Python reference reads the fifth shard directly. The `--sdpa` run uses Pillow, stock PyTorch BF16 scaled dot product attention, grid sampling, normalization and matrix products. The `--dense` control uses FP32 softmax. The original ordered reference remains available for diagnosing reduction-order effects. BF16 rounding differences accumulate over 50 residual blocks. The SDPA comparison checks prompt identity and cosine similarity of projected rows and first-token logits. DFlash-2 on and off must match byte-for-byte on prompts, projected rows, logits and greedy token IDs. The probe synchronizes explicitly before reporting encode latency.
