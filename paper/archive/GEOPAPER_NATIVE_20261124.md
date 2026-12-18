# GeoReasoner, GAEA, GLOBE: prepared evaluation, no jobs submitted

## What is prepared

- The fixed visual-grouped GeoGuessr split: 34,997 train / 7,495 validation /
  **7,504 test**, 124 output labels, 111 labels supported on test.
- Exact image hashes, the existing UI mask, existing rare-class cohorts, and
  the same five metrics as the fresh three-seed StreetCLIP comparator.
- Two **separate** tracks per model, as requested:
  1. `native`: the author's released inference recipe returns one country.
     Top-1 and the three Macro-F1 metrics are scored; **Top-5 is N/A**.
  2. `likelihood124`: our explicitly labelled extension ranks all 124 country
     names using sum log probability of the complete name plus end-of-turn.
     It returns all five requested metrics. Its Top-1 can differ from native.
- No fabricated country lists, duplicated Top-1 predictions, ground-truth GPS,
  true labels in prompts, test-set prompt selection, or silent model substitutes.
- No calls to `sbatch` or `srun`; no GPU inference or full model downloads have
  been performed during preparation.

This evaluates author-released pipelines on **our** masked country benchmark.
It does not reproduce the papers' original dataset scores or GPS metrics.

## Checkpoints and recipes

All metadata and source files are frozen under
`analysis/geopaper_native_20261124/primary_sources`; pins and exact prompts are
in `configs/geopaper_native_20261124.json`.

### GeoReasoner

- Official source: `lingli1996/GeoReasoner`, commit
  `c17450ec6bde852b75b7c11462165c2be7fa9d3e`, `GeoReasoner/infer.py`.
- Official weights: `ling1996/GeoReasoner_Models`, commit
  `78f085c66653b1efd623c2f1810aee35cca76611`.
- Both `train_reason.zip` and `train_loc.zip` contain `adapter_config.json`
  and real `adapter_model.bin` files. Range requests inspected the archive
  directories/configs without downloading the hundreds of MB of tensor data.
- Base: **Qwen/Qwen-VL-Chat**, not Qwen3-VL or Qwen2.5-VL.
- Preserve the author's reasoning + country/city JSON prompt and the base
  GenerationConfig (sampling enabled, top-p 0.3, maximum 512 new tokens).
- **Composition caveat:** the released infer.py calls
  `PeftModel.from_pretrained` twice with the same default adapter name.
  A tiny, CPU-only PEFT 0.6.2 probe showed the second load replacing the first
  adapter. This is a library-semantics probe, not a run with GeoReasoner weights.
  The same probe also detected a nested-wrapper state-dictionary prefix mismatch:
  the second adapter could silently retain freshly initialised tensors. The
  loader applies an explicit, bijective **wrapper-prefix-only** compatibility
  mapping and verifies every loaded value against the released checkpoint.
  It never changes tensor contents or sums the adapters. The CPU probe verified
  this compatibility repair on its tiny model; the real-weight GPU preflight
  remains mandatory.
  The worker verifies each adapter's tensors immediately after its load and
  records which remain unchanged after the second load. It follows the literal
  author recipe, without silently summing/merging weights or claiming two active
  adapters. Missing/mismatched weights block inference. Overwriting alone does
  not establish a paper error: location weights might already include the
  first stage's training. That lineage needs author clarification. Name this
  result **GeoReasoner, author-released inference recipe**, not an author-verified
  two-active-adapter repair or an independently verified training reproduction.
- Legacy Python 3.11 environment is isolated. The paper does not pin PEFT/base
  commit; the selected versions are declared, not presented as the authors' lock.

### GAEA

- Official adapter: `ucf-crcv/GAEA-7B`, commit
  `09349d6e449ae82dc0a7eec94546eab10d68ab9c`.
- Source: `ucf-crcv/GAEA`, commit
  `b9f9014de6fad0e2bcee3f36847ebfdb314a885e`,
  `inference/location_inference.py`.
- Base: **Qwen/Qwen2.5-VL-7B-Instruct** with its pinned revision.
- Primary recipe uses the GitHub geography/tourism preamble, city-and-country
  question, **20 new tokens**, greedy decoding, min 224²/max 2048² pixels,
  BF16 and FlashAttention 2. The slow native processor preserves these budgets.
- Its model-card example differs (another preamble, base processor defaults,
  128 new tokens). These recipes must not be described as identical. The chosen
  GitHub recipe is fixed before test; changing recipes requires a new output.
- The base revision is unspecified in the adapter release. The explicit pin
  here makes our run reproducible, but cannot establish the original training
  base was byte-identical. The existing strict loader verifies every adapter
  tensor across the Transformers module-name refactor.

### GLOBE

- Full checkpoint: `globe-project/GLOBE-Qwen2.5VL-7B`, commit
  `a8fa84641d7215d1626721b7d2c5a78c163a42cc`.
- Source: `lingli1996/GLOBE`, commit
  `cfc439b718c3e63446c3c79d807f9d6932580cb3`,
  `examples/train/grpo/globe/eval.py`.
- Preserve **PROMPT_COT**, including `<think>` and `<answer>`, the author's
  system message, temperature **0.1**, maximum **512** new tokens, frequency
  penalty **0.7**, and presence penalty **0.7**.
- Native inference uses a local OpenAI-compatible vLLM endpoint, matching the
  authors' client rather than approximating these penalties in a HF call.
- No added 802,816-pixel cap. Use the released processor. A single-sequence
  BF16 server with an 8,192-token context is prepared for MIG 35GB; the authors
  did not publish their exact server version/context configuration.
- The author's substring matching metric is not our country-classification
  metric. Keep raw answers and explicitly declare the common scoring adapter.

## Ranking extension and metric integrity

- The added country-only question is shared across models (GAEA keeps its
  expert preamble). It does not reuse the native predicted city/country or
  generated answer as evidence. No true country is supplied to inference.
- Score the fixed 124 label spellings with their full token sequences plus
  end-of-turn. Use **sum** log probability, not a validation/test-tuned length
  normalization. Ties use fixed class ID. Save all 124 scores per image.
- A token trie shares one visual prefill across candidates. Mutable KV caches
  are restored between branches. On validation, three fixed candidates are
  also scored by independent full forwards; mismatch blocks the full test.
- Two validation images must pass before any full-test evaluation. Preflight
  predictions are not mixed into test or used to report classification scores.
- Native country parsing uses explicit answer fields or the final field of
  a city/country answer. No fuzzy matching or scanning reasoning for a lucky
  country. Fixed equivalent-name aliases are declared before inference; a
  second exact-name table is also saved. Territories are not merged.
- Invalid/unmapped answers count as incorrect; no sample is dropped. Macro-F1
  averages the 111 test-supported classes. Cohorts follow the historical
  `unique_images` definition: group 1-19 has 36 test images, not 36 countries.
- Per-image journals are flushed and fsynced. Resume discards only an incomplete
  final line. A changed model/prompt/source/processor/runtime requires a new run.
- Reports recompute all scores from saved predictions and verify their hashes.
  Native Top-5 is null. Rows without complete results remain `not_run_or_incomplete`.
- Additional CPU validation used an actual tiny, randomly initialised Qwen2.5-VL
  with a synthetic image-token grid: cached trie scores versus independent full
  forwards differed by at most 9.54e-7. A META-device full-size Qwen2.5-VL model
  matched all 392 released GAEA adapter tensor names/shapes across the module
  rename. This checks implementation/compatibility, not model accuracy or the
  full released numerical weights. GPU validation with real checkpoints remains
  required before test.
- Native GLOBE request/decoder settings follow the author client. The likelihood
  extension deliberately scores raw model probabilities (no sampling penalties
  or temperature scaling); it is labelled separately and is not described as
  an original Top-5 protocol from the paper.

## Files and local checks

```powershell
python scripts/build_geopaper_native_config.py
python -m pytest tests/test_geopaper_native.py tests/test_geopaper_scoring.py tests/test_geobench_peft.py -q
python hpc/prepare_geopaper_native.py
```

The preparation tool creates a `.tar.gz` source bundle and
`artifacts/geopaper_native_preparation.json`. It neither uploads nor submits.
Inspect metadata again only when intentionally creating a **new** configuration;
do not silently refresh a published experiment's pins.

## Future HPC execution, only after a new run request

Everything must stay under `/datastore/binhvp/DinhThienPhuc`.
Keep the new source/runs directories printed in the preparation receipt.
The model cache is `models/geopaper_native`; original runs are untouched.

1. Upload and extract the bundle into its new `projects/geopaper_native_*` folder.
2. Explicitly set up isolated `modern`, `vllm`, and
   `legacy` environments using `hpc/setup_geopaper_native.sh`.
3. Allocate **one MIG 2g.35gb** through Slurm, following the shared-HPC policy.
   Set `GEO_RUNS` to the new run directory and run
   `bash hpc/run_geopaper_native.sh gaea` or `globe` inside that allocation.
   This wrapper never submits follow-up jobs. It refuses a login-node run.
4. Each wrapper performs download verification, validation preflight, native
   test, ranking preflight/test, then CPU reporting. GLOBE's API server is stopped
   before loading the HF scoring model, so two full models do not share VRAM.
5. Repeating the same command/output resumes committed image predictions.
   An environment/recipe change requires a newly named output directory.

Comparison outputs are `native_comparison.csv`, `likelihood124_comparison.csv`,
and `comparison.json`. Five columns: Top-1, Top-5, Macro-F1, Macro-F1 group 1-19,
Macro-F1 group 20-99; deltas are percentage points against the fresh three-seed
StreetCLIP LoRA672 + cosine LA + candidate rerank comparator.

**Current status: code prepared and CPU checks run; no HPC job, no full-checkpoint
GPU inference, and no new benchmark result is claimed.**
