# Qwen4 draft selection and precision

## Default draft selection

Hyperpan groups the drafter’s 248,064 packed rows into seven groups of 128-row chunks.
The 131,072 most frequent and special IDs determine which rows are useful across scripts.
Each slot reads the common group plus groups selected by its last 64 tokens.
Two extended Latin signs enable the remaining Latin rows. One sign suffices for Cyrillic,
common CJK, kana, Hangul or other scripts. Kana also enables common CJK. The drafter can
score up to 512 additional prompt IDs outside the selected groups.

A batch reads the union of its slots’ groups. Each slot selects candidates using its own mask.
The first pass uses two-bit codes and chunk maxima. DFlash proposes tokens, then the same
target model verifies them. Exact greedy decoding should yield the same tokens. With sampling,
a different proposal can change the realized sequence even with the same seed.

## PLE table precision

The default is the checkpoint’s original FP8 table. The compressed forms convert each
128-value row at load and look up BF16 values when the PLE layer gathers the row.
The checkpoint files stay unchanged.

| `--ngram-bits` | Bytes per row | Resident table | Scale group |
| --- | ---: | ---: | --- |
| 8 | 128 | 19.07 GiB | Original FP8 |
| 5 | 84 | 12.52 GiB | 32 values |
| 4 | 72 | 10.73 GiB | 16 values |

The load plan sizes the pinned table or the device allocation from the actual row stride.
The compressed forms require a resident table. Use 8 with `--ngram-ssd`.
Compressed PLE values can change the prompt state, so disk caches include the selected
precision and row stride in their fingerprint. The default FP8 fingerprint stays compatible.
In-memory snapshots belong to the core that created them.

## Output screening

The default approximate head screens with NVFP4 and rescores the top 128 candidates.
`--head3` uses three bits per weight and one scale byte per 32 weights. It rescores the
top 256 candidates using the original two-plane head. The coarser screen may miss a
candidate. Logprob requests and scoring retain the full head. The screen has no part
in computing the stored state of a given token sequence.

The flags are independent of each other, `--ultra` and the Swift hybrid prefill switches.
An explicit `--ngram-bits` value takes precedence over `HYPERPAN_NGRAM_BITS`.
`--head3` and `--no-head3` override `HYPERPAN_HEAD3` (1 or 0).

## Testing on a Spark

Use an exclusive GPU and the original 11-shard checkpoint for the native fixtures.
Set `HYPERPAN_MODELS` to the directory containing `qwen4-nvfp4` and `dflash2`.
Run the commands sequentially from the repository root with `bin` set to your build’s binary directory.

```bash
"$bin/kern_draft_tests" hotsel
"$bin/kern_draft_tests" hot 131072
"$bin/kern_draft_tests" many
"$bin/kern_prod_tests" packedcheck
"$bin/kern_ple_tests"
"$bin/engine_memplan_tests"
for bits in 8 5 4; do "$bin/load_tensors" --ngram-bits "$bits"; done
for mode in approx3 mask3 bits3; do "$bin/kern_head2_tests" "$mode"; done
```

To verify the generated script table, run `python3 -I tools/hot_vocab.py scripts "$HYPERPAN_MODELS/qwen4-nvfp4" scripts.inc` and compare the result with `src/kern/draft/vocab_scripts.inc`.
