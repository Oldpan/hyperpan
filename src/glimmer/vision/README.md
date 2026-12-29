# Muse-Glimmer image tower on GB10

The Glimmer engine loads vision by default. The HTTP service still accepts text only and reports `images: false`. Use the engine API or the probe below for images. HTTP image translation and cache identity belong to the next integration step.

## Storage and precision

- `vision::config` accepts the fixed Muse-Glimmer 1.5 architecture. It reads the 50 attention modes from the checkpoint, including the full-attention final layer. The 32×32 window order keeps even the narrow edge windows contiguous. RoPE uses one-based column frequencies followed by one-based row frequencies.
- The published checkpoint has 1,159 vision tensors and 1,730,770,120 payload bytes. The aligned device arena uses 1,730,769,920 bytes. Fifty global FP32 scales live in the host matrix descriptors. MXFP8 and NVFP4 codes stay packed in row order. Each SM121 GEMM expands one tile at a time into BF16, uses FP32 accumulation, then rounds to BF16. Both adapter linears have GELU in the TensorFold and GB10 implementations.
- The loader also accepts the same tensor names with all 300 block matrices exported in BF16 and the 350 scale tensors omitted. The resulting 809-tensor schema is tested with sparse files. An actual DERISKED checkpoint needs a compatible text model and index. Its outputs have not been evaluated here.
- `--no-vision` or `Options::vision = false` skips the vision-only shard, processor and all vision device allocations. The common index is still required. The CPU verifier checks all shard extents. The vision CPU test additionally checks every expected vision name, dtype and shape.
- The tower allocates a temporary arena for one image, then frees it before returning. Its size is `rows * 33680 + 2816` bytes with `rows = gh * gw`. The MLP area doubles as the patch input and projector output. Each active image retains `tokens * 6656 * 2` device bytes through the last prefill slice. A cached image ending at or before the cut retains none. Pure text bypasses this work.

## Media and engine API

`vision::decode` accepts up to 32 MiB of PNG, JPEG, BMP or GIF data. It uses the existing RGB decoder, including EXIF rotation, compositing onto white and the first GIF frame. External decoder fallback is disabled. `vision::data_url` accepts an image data URL. Both hash the original file bytes with SHA-256. For a future cache key, also include location, grid, pool factor and processor version. Equal placeholder IDs alone do not establish a cache hit.

Call `vision::image_budget(count, total, cfg.image_limit)` once per request. The default total is 65,536. Each image uses at most the smaller of 4,096 tokens and the integer share of the total. TensorFold's floor/ceil aspect search uses multiples of 28. The configured processor code is 1. The image filter here is explicitly Pillow BILINEAR with a widened triangle on downsampling and two rounded RGB8 passes. The local Zig implementations call bicubicPlanes, and Pillow's integer 1 denotes LANCZOS. The probe and independent oracle both use the explicit bilinear choice. Normalize RGB with `(x / 255 - .5) / .5` and pack raster patches as `[gh, gw, 2, 3, 14, 14]` with a repeated frame. Spatial pooling by two is available on grids divisible by four.

Expand each rendered image marker to `200080`, one `200092` per output row, then `200081`. Pass sorted, non-overlapping absolute `VisionSpan` ranges covering only the patch IDs. The suffix starts exactly at the first uncached token. It must remain consistent with each submitted slice. A span can supply an image or a complete host BF16 projection. A fully cached span can omit both.

```cpp
auto cfg = glimmer::vision::config(model);
auto image = glimmer::vision::decode(bytes, glimmer::vision::image_budget(1, 65536, cfg.image_limit));
glimmer::VisionSpan span{first_patch_index, image.grid.tokens(), &image};
engine.prepare_vision(slot, from_pos, std::span(ids).subspan(from_pos), {&span, 1});
```

Continue with normal `Engine::prefill` slices or grouped tails. `Engine::run` takes the same spans via `RunOptions::images`. The projector output already has weightless RMS normalization. Device copies replace text embeddings before the first language layer, including any raw tap rows. Prefill completion, explicit `release_prefill(slot)`, restore and decode release feature storage. Call `release_prefill` when abandoning a partially submitted request. A view from `vision_rows(slot)` expires at release.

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
  glimmer_vision_kernels >"$L/build.log" 2>&1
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
python3 "$T/reference.py" "$M" jobs.json "$L/off" "$L/ref"
"$B/glimmer_vision_probe" "$M" - jobs.json "$L/ref" reference
python3 "$T/compare.py" jobs.json "$L/off" "$L/on" "$L/ref"
```

The independent Python reference reads the fifth shard directly. It uses Pillow pixels, PyTorch matrix products, explicitly ordered FP32 reductions and a small NVRTC online attention implementation over contiguous head-major arrays. It loads no Hyperpan code. The optional `--dense` control uses stock PyTorch normalization, grid sampling and dense softmax. Differences in reduction order can grow through 50 BF16 residual blocks. Use separate directories to keep both sets of projections. The reference probe feeds the independent projections through the same 52-layer text engine. The comparison checks raw prompts, projected rows, all first-token logits and greedy IDs, including control tokens.
