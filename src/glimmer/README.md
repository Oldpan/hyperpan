# Glimmer on DGX Spark

This Linux target serves the text decoder in Meta Muse-Glimmer-1.5-30B-NVFP4 on GB10. The checkpoint, tokenizer and optional future drafter are external. See [NOTICE](../../NOTICE) and the license files under [kern](kern).

## Build and run

Use CUDA 13, GCC 13 or 14, CMake 3.28+, libcurl and the PCRE2 development headers. The model comparison executable also links CUPTI. Select the Linux targets explicitly because they are excluded from the default Qwen4 build.

```sh
./build.sh glimmer-cu130 all hyperpan-glimmer glimmer_cpu glimmer_verify glimmer_http_fixture glimmer_kernels glimmer_model hyperpan server_tests
B=build/glimmer-cu130/bin
M=/ai/models/llm/Muse-Glimmer-1.5-30B-NVFP4
"$B/glimmer_verify" "$M"
```

The verifier reads headers and tensor scales on the CPU. Wait for all downloads to finish before running the engine. Reserve the GPU exclusively and check available unified memory first. On this Spark, keep the Qwen4 process stopped for the entire GPU window.

```sh
"$B/hyperpan-glimmer" --model-dir "$M" --host 127.0.0.1 --port 8888 --alias Muse-Glimmer-1.5 --ctx 32768
```

The default context is 1,048,576 positions per slot. Each slot reserves 39 twelve-page sliding rings and 13 full-context page sets. Each 512-token page uses two planes of 272 bytes per token per layer, or 512 bytes per plane with `--kv-bf16`. The optional `--kv-gib` cap rejects configurations that cannot hold every configured slot. Slot histories and graphs are independent. This version serializes requests on a shared stream and workspace.

## API

- POST `/v1/chat/completions`, `/v1/completions` and `/v1/messages`. GET `/health`, `/props`, `/v1/models`, `/slots` and `/metrics`.
- Use `stream` for SSE and `stream_options.include_usage` for the final OpenAI usage chunk. Sampling accepts `temperature`, `top_p`, `top_k` and `seed`. Log probabilities are measured before truncation.
- The Spark prompt defaults to `xhigh` reasoning. Set `reasoning_effort` to `none` or `enable_thinking` to false for a direct reply. The renderer also supports Meta's bare assistant prompt. JSON schemas appear in the prompt. The Qwen4 vocabulary masks cannot constrain Glimmer.
- `cache_prompt` defaults to true. `cache_salt` partitions prefix matches. A rewind is rejected when the required sliding history has already wrapped. Only the last token of a fully matched prompt needs a fresh forward pass.
- The server accepts text inputs. Media token IDs are available in the tokenizer for future work. The current loader omits the vision tower and adapters.

## Execution

`load/weights.cpp` validates geometry, tensor extents, names, dtypes and the quantization manifest. It packs weights in bounded staging buffers and advises the OS to release file pages. Input and output embeddings keep independent W4A16 scales. Layer norms use a centered gain and the final norm uses its native gain.

`kern/kernels.cu` dispatches W4A16 batches of up to 64 rows, including single-token graph replay. Longer prompts use 2,304-row chunks with dynamic NVFP4 attention projections, calibrated NVFP4 SwiGLU and down projection, and BF16 FlashAttention-2. The two paths quantize activations differently. Use `--prefill-w4a16` for decode-precision comparisons and `--no-graph` to force eager launches.

`engine/engine.cpp` keeps stream and graph ownership in Hyperpan's GPU layer. A replay uploads positions and token IDs, launches the graph, and copies logits back asynchronously. CPU sampling requires one synchronization after the copy. Callers may supply a `Taps` object with optional device buffers of shape [rows, 6656] for raw embeddings and post-residual layers 1, 13, 25, 37 and 49. Tap requests take the eager path for one batch. Ordinary graphs contain no tap copies.

`text/` and `chat/` handle BPE, the templates and streaming ATEM calls. `server/` uses Hyperpan's HTTP transport, JSON, Messages translator and Anthropic writer.

## Reproduce the gates

Run the following commands from the repository root. The parity script needs Python Jinja2 and Hugging Face tokenizers. The HTTP fixture uses synthetic logits on loopback port 18888. The live smoke test uses 8888.

```sh
L=/tmp/glimmer_s1
mkdir -p "$L"
R=/ai/code/projects/glimmer-refs/Muse-Glimmer-1.5-DGX-Spark
python3 tests/glimmer/parity.py "$B/glimmer_cpu" "$M" "$R/scripts/chat_template.jinja" "$L/cpu.jsonl"
python3 tests/glimmer/loader.py "$B/glimmer_verify" "$M"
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
