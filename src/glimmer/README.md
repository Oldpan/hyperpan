# Glimmer on DGX Spark

This Linux target serves the text decoder in Meta Muse-Glimmer-1.5-30B-NVFP4 on GB10. The checkpoint, tokenizer and optional DFlash-2 drafter are external. See [NOTICE](../../NOTICE) and the license files under [kern](kern).

## Build and run

Use CUDA 13, GCC 13 or 14, CMake 3.28+, libcurl and the PCRE2 development headers. The model comparison executable also links CUPTI. Select the Linux targets explicitly because they are excluded from the default Qwen4 build.

```sh
./build.sh glimmer-cu130 all hyperpan-glimmer glimmer_cpu glimmer_verify glimmer_http_fixture glimmer_kernels glimmer_model glimmer_spec hyperpan server_tests
B=build/glimmer-cu130/bin
M=/ai/models/llm/Muse-Glimmer-1.5-30B-NVFP4
A="$M-assistant"
"$B/glimmer_verify" "$M" "$A"
```

The verifier reads headers and tensor scales on the CPU. Wait for all downloads to finish before running the engine. Reserve the GPU exclusively and check available unified memory first. On this Spark, keep the Qwen4 process stopped for the entire GPU window.

```sh
"$B/hyperpan-glimmer" --model-dir "$M" --host 127.0.0.1 --port 8888 --alias Muse-Glimmer-1.5 --ctx 1048576 --slots 8 --drafter "$A"
```

GB10 shares physical memory with Linux. The server checks MemAvailable, including reclaimable file cache. With `--kv-on-demand` (default), only the sliding rings are physically allocated at startup. CUDA VMM backs full-context K and V planes in 2 MiB chunks at fixed virtual addresses. A slot reset can release unused tails. Use `--no-kv-on-demand` for eager allocation. Monitor process VmSwap and system MemAvailable while running workloads.

The default context is 1,048,576 positions per slot. Each slot reserves 39 twelve-page sliding rings and 13 full-context page sets. Each 512-token page uses two planes of 272 bytes per token per layer, or 512 bytes per plane with `--kv-bf16`. The optional `--kv-gib` cap rejects configurations that cannot hold every configured slot. The scheduler admits up to eight active requests and rotates through groups of at most four streams for verification. Additional slots remain available for cache hits. The 128-entry graph cache keys on ordered slots and the verification shape. Use `--no-draft` for single-token decoding or `--no-graph` for eager execution. Startup warms the CUDA asynchronous pool with up to 2,048 MiB by default. The requested size is capped to leave 16 GiB plus draft-ring storage after loading the weights and KV. On hosts with sufficient headroom, the drafter configuration keeps an additional 9.65 GiB of MLP codes for wide verification. Both layouts share the original scale planes. Set `--mempool-warm-mib 0` to disable warming.

## API

- POST `/v1/chat/completions`, `/v1/completions` and `/v1/messages`. GET `/health`, `/props`, `/v1/models`, `/slots` and `/metrics`.
- Use `stream` for SSE and `stream_options.include_usage` for the final OpenAI usage chunk. Sampling accepts `temperature`, `top_p`, `top_k` and `seed`. Log probabilities are measured before truncation. Raw completions continue through EOT unless `stop_token_ids` includes 200008. EOS always terminates the sequence.
- The Spark prompt defaults to `xhigh` reasoning. Set `reasoning_effort` to `none` or `enable_thinking` to false for a direct reply. The server also accepts `chat_template_kwargs.enable_thinking`. The renderer also supports Meta's bare assistant prompt. JSON schemas appear in the prompt. The Qwen4 vocabulary masks cannot constrain Glimmer.
- `cache_prompt` defaults to true. `cache_salt` partitions prefix matches. A speculative rewind uses the highest physical row written, including rejected candidates. Compact snapshots hold the populated full planes and sliding suffix. Reuse stops at a change in prefill activation precision. `cache_prompt=false` bypasses lookup and snapshot creation. Only the last token of a fully matched prompt needs a fresh forward pass.
- The server accepts text inputs. Media token IDs are available in the tokenizer for future work. The current loader omits the vision tower and adapters.

## Copy drafting and caching

With a drafter, `--copy-wide 128` is the default. Use `--copy-wide 0` to keep DFlash-2 alone. One active decode stream can propose a linear continuation from the request itself, an OpenAI `prediction` of type `content` (string or text parts), line-numbered source, patch and JSON views, or a learned edit. The extra views affect proposals only. A miss uses the usual DFlash-2 tree. Multiple active streams use the tree.

The target checks a chain in at most two 64-row passes. Each pass keeps matching target draws up to the first disagreement and emits the target draw at that position. The first pass can supply the next anchor. Every verified token uses the same full target head, absolute position and random draw as ordinary decode. Rejected suffixes do not enter the assistant ring.

`--copy-corpus N` allocates a shared in-memory history in MiB. It is off by default. Only enable it among trusted callers because matching another request can change response time. A string `cache_salt`, including the empty string, excludes a request from all corpus reads and writes. Salted requests can still reuse private KV within the same salt. A request with `cache_prompt=false` bypasses persistent caches.

`--read-ahead` is enabled by default. When idle after a thinking turn, the server can prefill the visible reply and tool calls without private reasoning, so the next request can reuse the history its client actually sends. An incoming request cancels speculative work at a slice boundary. Use `--no-read-ahead` to disable it. The `glimmer_read_ahead_*` metrics track starts, completions, hits, cancellations, errors and rows processed.

Short prompts with matching projection precision can share projection reads. Attention and KV remain separate per slot. The scheduler prioritizes `service_tier=priority` and interactive streams without tools. Use `service_tier=flex` for background streams. `--agent-slice-ms 650` sets the time budget for consecutive prefill chunks beside unwatched requests. The scheduler checks elapsed time after each chunk. Active watched streams use smaller slices. Metrics include `glimmer_prefill_batches`, `glimmer_batched_prompts`, `glimmer_shared_prompt_tokens`, `glimmer_copy_accepted` and `glimmer_corpus_accepted`. Read `glimmer_draft_len`, `glimmer_kv_bytes` and `glimmer_kv_mapped_bytes` as gauges.

## Execution

`load/weights.cpp` validates geometry, tensor extents, names, dtypes and the quantization manifest. It packs weights in bounded staging buffers and advises the OS to release file pages. Input and output embeddings keep independent W4A16 scales. Layer norms use a centered gain and the final norm uses its native gain.

`kern/kernels.cu` dispatches W4A16 batches of up to 64 rows, including single-token graph replay. Longer prompts use 2,304-row chunks with dynamic NVFP4 attention projections, calibrated NVFP4 SwiGLU and down projection, and BF16 FlashAttention-2. Long single-request prefills overlap submission of two slices on one stream. A transient full-attention buffer holds the already packed 32-token KV tiles across contiguous chunks. It is released at completion or cancellation. The two paths quantize activations differently. Use `--prefill-w4a16` for decode-precision comparisons and `--no-graph` to force eager launches.

`engine/engine.cpp` keeps stream and graph ownership in Hyperpan's GPU layer. A warmed round uploads stream parameters, replays one combined CUDA graph and downloads the selected paths. Requests for log probabilities also download logits. The stream synchronizes once at the end. Use `--profile-rounds` for CUDA event timings on stderr.

`kern/round.cuh` uses raw target embeddings and mask IDs for the assistant. Its context receives interleaved BF16 residuals from layers 1, 13, 25, 37 and 49 for the last 2,048 prompt rows and each accepted path. The noncausal draft block has 16 rows. A one-bit screen shortlists vocabulary rows only for the assistant, followed by exact rescoring. Both greedy and sampled verification evaluate the full target head. Wide top-p sampling uses two radix passes over BF16 logit keys, with FP32 exponentials, deterministic fixed-point mass accumulation and token ID tie breaking. This can change draws exactly at a rounding boundary compared with the previous FP64 nucleus calculation. The selector proposes up to 63 nodes for one stream, 15 per stream at two or three streams and seven per stream at four. The target samples with the same position-keyed Gumbel noise regardless of tree shape. Each row attends to committed history and its own ancestors. The first split folds the tree in absolute key order using the same values as the stored KV, including the FP8 round trip. Verification widths are 64, 16, 16 and 8 per stream at concurrency one through four. Two compaction kernels commit the path across the sliding and full planes. `/metrics` reports aggregate rounds, proposals, accepted drafts, graph launches and cache reuse. `/slots` reports the current or most recent request per slot.

`text/` and `chat/` handle BPE, the templates and streaming ATEM calls. `server/` uses Hyperpan's HTTP transport, JSON, Messages translator and Anthropic writer.

## Reproduce the gates

Run the following commands from the repository root. The parity script needs Python Jinja2 and Hugging Face tokenizers. The HTTP fixture uses synthetic logits on loopback port 18888. The live smoke test uses 8888.

```sh
L=/tmp/glimmer_s3/regression
mkdir -p "$L"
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
