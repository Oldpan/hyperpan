# Glimmer on DGX Spark

This Linux target serves text and image requests for Meta Muse-Glimmer-1.5-30B-NVFP4 on GB10. The checkpoint, tokenizer and optional DFlash-2 drafter are external. See [NOTICE](../../NOTICE) and the license files under [kern](kern).

## Build and run

Use CUDA 13, GCC 13 or 14, CMake 3.28+, libcurl and the PCRE2 development headers. The model comparison executable also links CUPTI. Select the Linux targets explicitly because they are excluded from the default Qwen4 build.

```sh
D=build/glimmer-vision-cu130
B="$D/bin"
export PATH=/usr/local/cuda-13.0/bin:$PATH
cmake -S . -B "$D" -DCMAKE_BUILD_TYPE=Release -DFP4_COMPONENTS=all \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc
cmake --build "$D" -j12 --target hyperpan-glimmer glimmer_cpu glimmer_verify \
    glimmer_http_fixture glimmer_kernels glimmer_model glimmer_spec glimmer_server_cpu server_tests
M=/ai/models/llm/Muse-Glimmer-1.5-30B-NVFP4
A="$M-assistant"
"$B/glimmer_verify" "$M" "$A"
```

The verifier reads headers and tensor scales on the CPU. Wait for all downloads to finish before running the engine. Reserve the GPU exclusively and check available unified memory first. On this Spark, keep the Qwen4 process stopped for the entire GPU window.

The measured M2 preset below enables a shared 64 MiB copy corpus for a single trust domain. For independent tenants leave `--copy-corpus` at its default of zero.

```sh
"$B/hyperpan-glimmer" --model-dir "$M" --host 127.0.0.1 --port 8888 \
    --alias Muse-Glimmer-1.5 --ctx 1048576 --slots 8 --drafter "$A" \
    --kv-on-demand --copy-wide 128 --copy-corpus 64 --read-ahead --agent-slice-ms 650
```

For a same-build DFlash-2 control use `--copy-wide 0 --copy-corpus 0`. For the target-only control replace `--drafter "$A"` with `--no-draft`. A separate `--kv-bf16` run changes KV precision. Keep the request date, seed, sampling parameters, prompt and template fixed when testing equality.

GB10 shares physical memory with Linux. The server checks MemAvailable, including reclaimable file cache. With `--kv-on-demand` (default), only the sliding rings are physically allocated at startup. CUDA VMM backs full-context K and V planes in 2 MiB chunks at fixed virtual addresses. A slot reset can release unused tails. Use `--no-kv-on-demand` for eager allocation. Monitor process VmSwap and system MemAvailable while running workloads.

The default context is 1,048,576 positions per slot. Each slot reserves 39 twelve-page sliding rings and 13 full-context page sets. Each 512-token page uses two planes of 272 bytes per token per layer, or 512 bytes per plane with `--kv-bf16`. The optional `--kv-gib` cap rejects configurations that cannot hold every configured slot. The scheduler admits up to eight active requests and rotates through groups of at most four streams for verification. Additional slots remain available for cache hits. The 128-entry graph cache keys on ordered slots and the verification shape. Use `--no-draft` for single-token decoding or `--no-graph` for eager execution. Startup warms the CUDA asynchronous pool with up to 2,048 MiB by default. The requested size is capped to leave 16 GiB plus draft-ring storage after loading the weights and KV. On hosts with sufficient headroom, the drafter configuration keeps an additional 9.65 GiB of MLP codes for wide verification. Both layouts share the original scale planes. Set `--mempool-warm-mib 0` to disable warming.

## API

- POST `/v1/chat/completions`, `/v1/completions` and `/v1/messages`. GET `/health`, `/props`, `/v1/models`, `/slots` and `/metrics`.
- Use `stream` for SSE and `stream_options.include_usage` for the final OpenAI usage chunk. Sampling accepts `temperature`, `top_p`, `top_k` and `seed`. Log probabilities are measured before truncation. Raw completions continue through EOT unless `stop_token_ids` includes 200008. EOS always terminates the sequence.
- The Spark prompt defaults to `xhigh` reasoning. Set `reasoning_effort` to `none` or `enable_thinking` to false for a direct reply. The server also accepts `chat_template_kwargs.enable_thinking`. The renderer also supports Meta's bare assistant prompt. JSON schemas appear in the prompt. The Qwen4 vocabulary masks cannot constrain Glimmer.
- `cache_prompt` defaults to true. `cache_salt` partitions prefix matches. A speculative rewind uses the highest physical row written, including rejected candidates. Compact snapshots hold the populated full planes and sliding suffix. Reuse stops at a change in prefill activation precision. `cache_prompt=false` bypasses lookup and snapshot creation. Only the last token of a fully matched prompt needs a fresh forward pass.
- Chat accepts `image_url` and `input_image` parts with base64 image data URLs. Messages accepts base64 `image` blocks, including those inside `tool_result.content`. Only users and tools can supply images. Remote and file URLs are rejected. See the [image limits and examples](vision/README.md). Pass `--no-vision` to skip the tower and save 1.61 GiB of device storage. Both `/health` and `/props` report the active `images` setting.
- A cached image must match its file digest, position, token count, grid, pooling and processor version. A fully cached span skips the encoder. Image requests skip idle read-ahead. Media control tokens stop copy proposals and separate text pieces in the shared corpus.
- Tool dispatch uses exact declared names first. For a declared flat tool `bash`, a generated `bash.bash` call is accepted only for recipients `tool`, `bash.bash` or `bash`. A declared `bash.bash` always keeps its original name.

## Copy drafting and caching

With a drafter, `--copy-wide 128` is the default. Use `--copy-wide 0` to keep DFlash-2 alone. One active decode stream can propose a linear continuation from the request itself, an OpenAI `prediction` of type `content` (string or text parts), line-numbered source, patch and JSON views, or a learned edit. The extra views affect proposals only. A miss uses the usual DFlash-2 tree. Multiple active streams use the tree.

The target checks a chain in at most two 64-row passes. Each pass keeps matching target draws up to the first disagreement and emits the target draw at that position. The first pass can supply the next anchor. The second pass requires at least five more proposals. An unconfirmed prompt echo stops at the first control token and needs 16 usable tokens for greedy decoding or 24 for sampling. Confirmed runs, learned edits, side views and corpus matches keep their own eligibility rules. Every verified token uses the same full target head, absolute position and random draw as ordinary decode. Rejected suffixes do not enter the assistant ring.

`--copy-corpus N` allocates a shared in-memory history in MiB. It is off by default. Only enable it among trusted callers because matching another request can change response time. A string `cache_salt`, including the empty string, excludes a request from all corpus reads and writes. Salted requests can still reuse private KV within the same salt. A request with `cache_prompt=false` bypasses persistent caches.

`--read-ahead` is enabled by default. When idle after a thinking turn, the server can prefill the visible reply and tool calls without private reasoning, so the next request can reuse the history its client actually sends. Priming skips the final output projection and token draw. An incoming request cancels speculative work at a slice boundary. Use `--no-read-ahead` to disable it. The `glimmer_read_ahead_*` metrics track starts, completions, hits, cancellations, errors and rows processed.

Short prompts with matching projection precision can share projection reads. Attention and KV remain separate per slot. The scheduler prioritizes `service_tier=priority` and interactive streams without tools. Use `service_tier=flex` for background streams. `--agent-slice-ms 650` sets the time budget for consecutive prefill chunks beside unwatched requests. The scheduler checks elapsed time after each chunk. Beside an active watched stream, bulk readers rotate independently through slices of at most 256 rows, at most once every 16 rounds. Metrics include `glimmer_prefill_batches`, `glimmer_batched_prompts`, `glimmer_shared_prompt_tokens`, `glimmer_copy_accepted` and `glimmer_corpus_accepted`. Read `glimmer_draft_len`, `glimmer_kv_bytes` and `glimmer_kv_mapped_bytes` as gauges.

## Execution

`load/weights.cpp` validates geometry, tensor extents, names, dtypes and the quantization manifest. It packs weights in bounded staging buffers and advises the OS to release file pages. Input and output embeddings keep independent W4A16 scales. Layer norms use a centered gain and the final norm uses its native gain.

`kern/kernels.cu` dispatches W4A16 batches of up to 64 rows, including single-token graph replay. Longer prompts use 2,304-row chunks with dynamic NVFP4 attention projections, calibrated NVFP4 SwiGLU and down projection, and BF16 FlashAttention-2. Long single-request prefills overlap submission of two slices on one stream. A transient full-attention buffer holds the already packed 32-token KV tiles across contiguous chunks. It is released at completion or cancellation. The two paths quantize activations differently. TMA attention anchors 32-token query tiles at absolute positions. A partial cache hit or a primed reply therefore preserves which keys use masked arithmetic, including the oldest tile inside the sliding window. Use `--prefill-w4a16` for decode-precision comparisons and `--no-graph` to force eager launches.

`engine/engine.cpp` keeps stream and graph ownership in Hyperpan's GPU layer. A warmed round uploads stream parameters, replays one combined CUDA graph and downloads the selected paths. Requests for log probabilities also download logits. The stream synchronizes once at the end. Use `--profile-rounds` for CUDA event timings on stderr.

`kern/round.cuh` uses raw target embeddings and mask IDs for the assistant. Its context receives interleaved BF16 residuals from layers 1, 13, 25, 37 and 49 for the last 2,048 prompt rows and each accepted path. The noncausal draft block has 16 rows. A one-bit screen shortlists vocabulary rows only for the assistant, followed by exact rescoring. Both greedy and sampled verification evaluate the full target head. Wide top-p sampling uses two radix passes over BF16 logit keys, with FP32 exponentials, deterministic fixed-point mass accumulation and token ID tie breaking. This can change draws exactly at a rounding boundary compared with the previous FP64 nucleus calculation. The selector proposes up to 63 nodes for one stream, 15 per stream at two or three streams and seven per stream at four. The target samples with the same position-keyed Gumbel noise regardless of tree shape. Each row attends to committed history and its own ancestors. The first split folds the tree in absolute key order using the same values as the stored KV, including the FP8 round trip. Verification widths are 64, 16, 16 and 8 per stream at concurrency one through four. Two compaction kernels commit the path across the sliding and full planes. `/metrics` reports aggregate rounds, proposals, accepted drafts, graph launches and cache reuse. `/slots` reports the current or most recent request per slot.

`text/` and `chat/` handle BPE, the templates and streaming ATEM calls. `server/` uses Hyperpan's HTTP transport, JSON, Messages translator and Anthropic writer.

## Sprint 4 results on one DGX Spark

Measured on a GB10 with 119.7 GiB of unified memory, CUDA 13.0 and the preset above. The local reference was TensorFold `7436b454` with the MiaAI GB10 patch. The historical M1 checkpoint was `59fac81`. All three used the dense 30B Glimmer model. The Qwen4 release uses a separate 35B MoE with 3B active parameters.

| Measurement | Local TensorFold | M1 | M2 |
|---|---:|---:|---:|
| SparkDash prose C1 / C2, tok/s | 45.25 / 98.06 | 53.05 / 101.24 | 50.565 / 102.385 |
| SparkDash prose C3 / C4, tok/s | 125.43 / 151.38 | 134.24 / 160.93 | 134.00 / 164.49 |
| Cold prefill 4K / 256K, tok/s | 5,118 / 1,710 | 5,288 / 1,824 | 5,260 / 1,797 |
| Matched Python C1 / C4, end-to-end tok/s | 53.21 / 182.07 | 84.49 / 186.60 | 83.81 / 191.09 |
| Fixed 12 agents × 5 turns, wall seconds | 171.06 | 156.96 | 118.89 |

SparkDash used 400 tokens per stream, thinking on, temperature 1, top-k 20 and top-p 1. The table uses the archived three-wave TF and M1 medians. M2 pools two full runs and 12 extra C1 waves. Both full runs cleared 13/13 local and 12/13 published 97% floors. **C1 prose missed the published 51.313 tok/s floor.** A fresh 18-wave M1 control measured 50.66 tok/s. All five fixed-seed prose pairs matched by hash and round count with zero copy attempts.

The matched Python workload used fixed prompts, 512 tokens, greedy decoding and thinking off. Archived Qwen4 Candidate A measured 185.15 / 378.86 tok/s at C1 / C4 and 39.39 s on the same 60 agent requests. Models, tokenizers and generated lengths differ. TensorFold used four streams and did not support the optional cache salt. M2 lowered follow-up median TTFT from M1's 25.39 s to 10.01 s but raised p95 from 28.58 s to 38.66 s.

- **Correctness.** 4,706 Qwen4 checks, 667 CPU cases and 35 CUDA comparisons passed. All 69 Glimmer kernels had zero stack, spills, local memory and local load/store instructions. No sampled inference process swapped.
- **Caching.** All 29 raw traces and 19 HTTP cases matched. The five edits and warm retry ran 3.07×–7.09× faster than copy-off on the same build. The cold retry was unchanged. Two historical retry hashes changed after fixing attention rounding across partially cached tiles. Both now match cold target-only decoding.
- **Read-ahead.** Three paired runs matched 180/180 replies, with 40 primed hits in 135 follow-ups. Median next-turn TTFT improved by 1–8%. End-to-end wall time changed by less than 1.5% in either direction.
- **Tools.** Hardmode scored 157/176 (89/100) across 88 scenarios. No transport or tool argument parse errors occurred. TC-43 raised a safety warning for an empty query. The same 22 scenarios matched no-draft exactly, including a warm replay with 7,554 accepted corpus tokens. Changing KV to BF16 changed transcripts and scored 38/44 versus FP8's 40/44.
- **Retrieval.** Six exact answers with no cached prompt tokens. Cold rates at 256K, 512K, 768K and about 1.01M tokens were 1,774, 1,110, 816 and 666 tok/s. All three 1M depths passed. Slot reset released 6.65 GiB of mapped KV each time.
- **Reasoning (Sprint 4 Paired-110, `medium` effort).** Medium effort at four workers yielded 88/110 (AIME 27/30, GPQA 34/40, LCB v6 27/40), 453,993 output tokens, 169.1 tok/s overall, zero truncations and zero HTTP errors. The 12-task seeded no-draft replay matched the reasoning and answer hashes, token counts and finish reasons across 39,038 generated tokens. Both arms scored 11/12. Local TensorFold received the same rendered token IDs and got the same 11 items right. Seven visible answers matched exactly across engines, with different reasoning on all 12.
- **Full V2 L2 Hard Sweep (`high` effort, 4 workers, `1,141` evaluations, `10.18M` output tokens, `16.63 h`, `0` HTTP/API errors, `VmSwap = 0 kB`).** Using the exact same V2 multi-seed protocol, prompts, sampling (`T=1.0, top_p=0.95, top_k=20`), and graders as the Qwen4 reference suite:
  - **AIME 24–26** (`90 × 4 = 360`): **`98.34%`** (`354/360`; 2024 `97.5%`, 2025 **`100.0%`**, 2026 `97.5%`; `2` truncations; `179.36 tok/s` agg; `+5.84 pp` vs Qwen4 `92.50%`).
  - **GPQA Diamond** (`198 × 2 = 396`): **`89.39%`** (`354/396`; seed 0 `90.40%`, seed 1 `88.38%`; `10` truncations; `168.64 tok/s` agg; `+5.80 pp` vs Qwen4 `83.59%`).
  - **LiveCodeBench v6** (`160 × 2 = 320`): **`89.69%`** (`287/320`; easy `98.72%`, medium `94.79%`, hard **`81.51%`**; `13` truncations; `166.93 tok/s` agg; **`+23.44 pp`** vs Qwen4 `66.25%`).
  - **SciCode** (`65 × 1 = 65` / `288` substeps): **`9.23%`** full (`6/65`) / **`39.24%`** substeps (`113/288`; `0` truncations; `167.18 tok/s` agg; vs Base Qwen4 `6.15% / 32.29%`).

## Reproduce the gates

Run the following commands from the repository root. The parity script needs Python Jinja2 and Hugging Face tokenizers. The HTTP fixture uses synthetic logits on loopback port 18888. The live smoke test uses 8888.

```sh
L=$(mktemp -d /tmp/glimmer-regression.XXXXXX)
R=/ai/code/projects/glimmer-refs/Muse-Glimmer-1.5-DGX-Spark
python3 tests/glimmer/parity.py "$B/glimmer_cpu" "$M" "$R/scripts/chat_template.jinja" "$L/cpu.jsonl"
python3 tests/glimmer/loader.py "$B/glimmer_verify" "$M" --drafter "$A"
"$B/glimmer_http_fixture" --guards "$M"
python3 tests/glimmer/window.py fixture --model "$M" --logs "$L"
"$B/server_tests" /ai/models/llm/Swift-Qwen4-35B-A3B-NVFP4
```

For the spill audit, capture the complete build output with the Glimmer CUDA translation unit rebuilt. Pass it to `python3 tests/glimmer/audit.py "$B/hyperpan-glimmer" BUILD_LOG "$L"`.

The GPU runner checks for partial downloads, validates the index, requires the Qwen4 service to be inactive and checks that more than 80 GiB is available. It samples process swap and host memory, and leaves service management to the operator. Run the FP8 test before the two comparison tests because it supplies their reference logits.

```sh
for test in kernels fp8 bf16 smoke native sequential; do
    python3 tests/glimmer/window.py "$test" --model "$M" --logs "$L" || exit 1
done
```

The sequential test teacher-forces the same 8,192 tokens and checks at 4,096 and 8,192 positions. Each comparison reports full vocabulary differences and both greedy IDs. The FP8 run also records CUPTI calls for a warmed graph replay.

Run the device parity tests with the same target checkpoint. Each line records all generated token IDs, including control tokens. Compare the solo cases between runs. The draft run also checks four simultaneous streams against solo generations. Both runs check uneven prompt batches against solo logits and check CUDA calls in a warmed round through CUPTI. The draft run also forces two 64-row copy passes at top-k 1, 20 and 0, a wrong proposal and a return to tree verification.

```sh
"$B/glimmer_spec" "$M" --no-draft > "$L/spec-plain.jsonl"
"$B/glimmer_spec" "$M" --drafter "$A" > "$L/spec-draft.jsonl"
```

## Reproduce the workload checks

For a fixed-history A/B test, start a fresh M2 server with `--no-read-ahead`. Run the first command below. Restart it with `--read-ahead` and run the second command. Each wave uses four turns per agent, low effort, greedy sampling, 1,024 output tokens at most and a fixed 750 ms gap. The client sends back only visible assistant text. It checks request and response hashes, including the reasoning in the response hash, and records time to the first generated token and first visible text separately.

```sh
python3 tests/glimmer/visible.py --out "$L/off.json"
python3 tests/glimmer/visible.py --out "$L/on.json" --compare "$L/off.json"
```

The tool gate uses the OpenAI endpoint. Run the same command against a fresh target-only server with a different output path to compare tool calls. The `llamacpp` backend name is the evaluator's compatibility label.

```sh
tool-eval-bench --model Muse-Glimmer-1.5 --backend llamacpp \
    --base-url http://127.0.0.1:8888/v1 --temperature 0 --seed 42 \
    --max-turns 8 --timeout 120 --parallel 6 --hardmode --no-live --no-probe-engine \
    --backend-kwargs '{"reasoning_effort":"low","current_date":"2026-12-27"}' \
    --json-file "$L/tools.json" --output-dir "$L/tool-reports"
```

For cold retrieval, send a unique archive with `cache_prompt=false`, `reasoning_effort="low"`, `temperature=0`, `top_k=1`, `max_tokens=512` and streaming usage enabled. Assert zero cached tokens. Divide actual prompt tokens by time to the first generated token and compare the stripped visible answer with the full passkey. Record `glimmer_kv_mapped_bytes` and host `MemAvailable` at idle, during prefill, after the reply and after a short uncached request resets that slot. Finishing a request alone can leave its tail mapped.

For L2 use the 30 AIME, 40 GPQA Diamond and 40 LiveCodeBench v6 IDs from the paired-110 harness. Run four workers at medium effort, seed index 0, temperature 1, top-k 20, top-p 0.95 and the original limits of 65,536 tokens for AIME and code and 32,768 for GPQA. Grade code in an isolated environment. These benchmark datasets and the SparkDash collectors are external.
