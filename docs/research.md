# Gujarati ASR SOTA — Primary-Source Research Report

This report synthesizes ground-truth evaluation specifications, prior-attempt lessons, model/training primary documentation, and dataset specifications for beating the current Gujarati ASR state of the art on `gujarati-asr-bench`.

---

## 1. `gujarati-asr-bench` Ground Truth

### 1.1 Exact Text Normalization Rules (`gu-normalizer/1`)

All reference and hypothesis strings pass through [`gujasr/normalize.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/normalize.py#L7-L15) (`NORMALIZER_VERSION = "gu-normalizer/1"`), which delegates directly to `normalize_gujarati` and `compute_utterance_metrics` in [`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gu_normalizer.py#L13-L110). The exact normalization pipeline is:

1. **Empty/None guard:** Empty or `None` input returns `""` ([`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L27-L28)).
2. **Unicode normalization:** **NFC** (`unicodedata.normalize("NFC", str(text))`) — *not* NFKC ([`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L29)).
3. **Zero-width & invisible character removal:** Strips `[\u200b\u200c\u200d\ufeff\u00ad]` (ZWSP, ZWNJ, ZWJ, BOM, soft hyphen) with `""` ([`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L17), [L30](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L30)).
4. **Gujarati-to-ASCII digit mapping:** Translates `"૦૧૨૩૪૫૬૭૮૯"` → `"0123456789"` via `str.maketrans` ([`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L14), [L31](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L31)).
5. **Punctuation replacement:** `re.compile(r"[^\w\s\u0A80-\u0AFF]", flags=re.UNICODE)` replaces any character outside `\w`, `\s`, or the Gujarati Unicode block (`\u0A80–\u0AFF`, which preserves matras/vowel signs/anusvara) with a single space `" "` ([`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L20), [L32](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L32)). This removes ASCII punctuation, Indic danda/double-danda, and smart quotes.
6. **Underscore replacement:** `re.compile(r"_+")` replaces underscores (matched by `\w` in step 5) with `" "` ([`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L21), [L33](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L33)).
7. **Whitespace collapse & lowercase:** `re.compile(r"\s+")` → `" "`, `.strip().lower()` ([`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L22), [L34](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L34)).

**Diagnostic flags computed alongside metrics** ([`gu_normalizer.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gu_normalizer.py#L38-L78)):
- `script_drift`: Over characters matching `ch.isalpha() or ("\u0900" <= ch <= "\u0DFF")` in the *raw* hypothesis, counts non-Gujarati (`not "\u0A80" <= ch <= "\u0AFF"`). Sets `drift_flag = 1` if `(non_guj >= 2 and ratio > 0.05) or ratio > 0.15`.
- `loop_flag`: On normalized hypothesis words (when `len(words) >= 6`), flags `1` if any single word repeats `>= 4` consecutive times or any 2-gram / 3-gram occurs `>= 5` times.

---

### 1.2 Benchmark Datasets, Splits, Counts, and Scoring Protocol

Pinned dataset definitions live in [`gujasr/manifests.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/manifests.py#L3-L28) and loader logic in [`run_baselines_optimized.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L72-L73), [L230-L288](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L230-L288):

| Key | Hugging Face Repo & Config | Split | Pinned Revision | Expected Rows | Text Column Priority | Domain |
|---|---|---|---|---:|---|---|
| `fleurs` | `google/fleurs` (`gu_in`, `gu_in/test-00000-of-00001.parquet`) | `test` | `fdd74f7cdf01fc7641ab3072b6a38d364b3667f6` | **1,000** | `transcription`, `raw_transcription`, `text` | Read speech, FLoRes domain |
| `indicvoices` | `ai4bharat/IndicVoices` (`gujarati`) | `valid` | `c96f9088f138cf89d419da7e8e643e1f05c00a87` | **2,968** *(2,970 raw; 2 dropped `<0.30s` or empty)* | `text`, `normalized`, `verbatim`, `transcription` | Spontaneous, crowd-sourced |
| `kathbath` | `ai4bharat/Kathbath` (`gujarati`) | `valid` | `5b9e92849222026d9141acba4e8434fe816396bf` | **2,905** | `text`, `transcription` | Narrative & conversational prompts |
| **Total** | — | — | — | **6,873** | — | — |

**Audio preprocessing & evaluation metrics** ([`gujasr/metrics.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/metrics.py#L13-L148), [`gujasr/report.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/report.py#L76-L195), [`configs/full.json`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/configs/full.json#L1-L14)):
- Audio is decoded to **16,000 Hz mono float32** (`resample_poly` when `sr != 16000`); rows with empty reference or `duration_s < 0.30` are skipped ([`run_baselines_optimized.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L210-L279)).
- **Per-dataset CER / WER:** Edit-weighted corpus rate (`100.0 * sum(edits) / sum(ref_lengths)` via `jiwer.process_characters` / `jiwer.process_words`), skipping utterances with `ref_len == 0` ([`metrics.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/metrics.py#L24-L55)).
- **Macro CER / WER:** Unweighted mean of the 3 per-dataset corpus rates ([`metrics.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/metrics.py#L123-L124), [`report.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/report.py#L136-L148)). Ranking requires `coverage >= 0.99` on all 3 datasets ([`report.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/report.py#L126)).
- **Confidence intervals & significance:** 2,000-resample utterance bootstrap (`seed=0`, $\alpha=0.05$) for per-dataset and macro CER CIs, plus paired utterance bootstrap against the #1 reference model (`bodhan` / `indic-transcribe-core`) ([`configs/full.json`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/configs/full.json#L12-L13), [`report.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/report.py#L156-L195)).
- **Failure accounting:** Failed inference outputs are stored with `failure_tag` and excluded from scoring queries ([`gujasr/store.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/store.py#L114-L126)), making `n/expected` coverage explicit.

---

### 1.3 Current SOTA Leaderboard to Beat

From [`results/harness/leaderboard.md`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/results/harness/leaderboard.md#L5-L78) and [`results/harness/leaderboard.json`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/results/harness/leaderboard.json#L22-L904):

#### Three-Dataset Macro Rankings

| # | Model | Macro CER (%) | 95% CI | Macro WER (%) | Coverage (N) |
|---:|---|---:|---|---:|---:|
| **1** | **`indic-transcribe-core`** *(SOTA to beat)* | **4.26** | 4.09–4.44 | **14.58** | 6873/6873 |
| **2** | **`sravaani-1.0`** | **5.12** | 4.94–5.30 | **17.01** | 6873/6873 |
| 3 | `gemma-4-E4B-ctx` *(oracle probe)* | 6.35 | 6.16–6.55 | 20.02 | 6873/6873 |
| 4 | `gemma-4-E4B-stage2-sft` | 6.35 | 6.18–6.52 | 19.97 | 6872/6873 |
| 5 | `gemma-4-E4B-sft` | 6.44 | 6.27–6.61 | 20.22 | 6873/6873 |
| 6 | `gemma-4-E4B-step5` | 10.01 | 9.77–10.27 | 27.92 | 6873/6873 |
| 7 | `gemma-4-E4B-it` | 10.71 | 10.37–11.08 | 28.80 | 6873/6873 |
| 8 | `whisper-gujarati-small` | 18.88 | 18.38–19.39 | 34.72 | 6873/6873 |
| 9 | `whisper-small` | 119.52 | 117.21–122.05 | 280.02 | 6873/6873 |

#### Per-Dataset Breakdown (Top Baselines & Gemma Best)

| Model | Dataset | N | CER (%) | 95% CI | WER (%) | Drift % | Loop % | RTF |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `indic-transcribe-core` | `fleurs` | 1000/1000 | **5.01** | 4.58–5.48 | **15.87** | 0.0 | 0.0 | 0.0775 |
| `indic-transcribe-core` | `indicvoices` | 2968/2968 | **5.36** | 5.12–5.62 | **15.88** | 0.0 | 0.8 | 0.0760 |
| `indic-transcribe-core` | `kathbath` | 2905/2905 | **2.41** | 2.30–2.51 | **12.00** | 0.0 | 0.0 | 0.0810 |
| `sravaani-1.0` | `fleurs` | 1000/1000 | 5.37 | 4.96–5.83 | 17.36 | 0.0 | 0.0 | 0.0078 |
| `sravaani-1.0` | `indicvoices` | 2968/2968 | 7.31 | 6.98–7.66 | 20.95 | **17.3** | **1.0** | 0.0065 |
| `sravaani-1.0` | `kathbath` | 2905/2905 | 2.67 | 2.55–2.78 | 12.73 | 0.1 | 0.0 | 0.0063 |
| `gemma-4-E4B-stage2-sft` | `fleurs` | 1000/1000 | 5.59 | 5.28–5.91 | 19.08 | 0.0 | 0.0 | 0.0160 |
| `gemma-4-E4B-stage2-sft` | `indicvoices` | 2967/2968 | 9.09 | 8.76–9.45 | 23.54 | 0.0 | 0.3 | 0.0182 |
| `gemma-4-E4B-stage2-sft` | `kathbath` | 2905/2905 | 4.38 | 4.21–4.54 | 17.30 | 0.0 | 0.0 | 0.0147 |

Key observation: `sravaani-1.0` trails `indic-transcribe-core` by only **+0.35 CER** on FLEURS and **+0.26 CER** on Kathbath, while running ~12× faster (RTF ~0.0065 vs ~0.078), but loses **+1.95 CER** on IndicVoices where it exhibits **17.3% script drift** and **1.0% repetition loops** ([`leaderboard.md`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/results/harness/leaderboard.md#L41-L43), [L60-L76](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/results/harness/leaderboard.md#L60-L76)).

---

### 1.4 Model Wrappers & Evaluation Harness Mechanics

[`gujasr/adapters.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/gujasr/adapters.py#L22-L27) delegates adapter construction to `build_adapter(key)` in [`run_baselines_optimized.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L763-L780):

- **`SraVaaniAdapter` (`sravaani-1.0`)** ([`run_baselines_optimized.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L666-L733)):
  - Loads `ARTPARK-IISc/SraVaani-1.0` via `transformers.AutoModel.from_pretrained(..., trust_remote_code=True)`.
  - `batch_mode = "multi_file_batch_with_fallback"`.
  - `transcribe_batch` writes each duration-bucketed audio array as a 16 kHz mono `PCM_16` `.wav` into `/dev/shm` (or `tempfile.gettempdir()`), calls `self.model.transcribe(tmp_paths, return_hypotheses=True)`, and extracts `getattr(first, "text", first)`. On batch failure, falls back to item-by-item `transcribe(path, return_hypotheses=True)`.
  - *Caveat:* In a full re-run reported in [`gujarati-asr-bench/README.md`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/README.md#L151-L154), `/dev/shm` writes caused 96/6,873 failed reads (logged and excluded from coverage).
- **`BodhanAdapter` (`indic-transcribe-core`)** ([`run_baselines_optimized.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L735-L760)):
  - Downloads `bodhan-ai/indic-transcribe-core` with `snapshot_download`, adds `model_dir` to `sys.path`, and loads `indic_transcribe.IndicTranscribe.from_pretrained(model_dir)`. *(Model card / architecture: ~1.2B-parameter encoder-decoder derived from `nvidia/canary-1b-v2` with a 32-layer FastConformer encoder, 24-layer Transformer decoder, and 7,152-token BPE vocabulary; [HF model card](https://huggingface.co/bodhan-ai/indic-transcribe-core), [IndicStack](https://indicstack.ai).)*
  - Uses `serial_fallback`: writes a single `PCM_16` WAV to `/dev/shm` and calls `self.asr(tmp_path, lang="gu")`.
- **`IndicConformerAdapter` (`indicconformer-600m`)** ([`run_baselines_optimized.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L631-L664)):
  - Downloads `ai4bharat/indic-conformer-600m-multilingual`, loads HF/ONNX wrapper with `trust_remote_code=True, local_files_only=True`, and runs serial inference `self.model(waveform, "gu", "rnnt")`. (Not present in `configs/full.json` or `leaderboard.md`.)
- **`WhisperAdapter` (`whisper-small`, `whisper-gujarati-small`)** ([`run_baselines_optimized.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L344-L486)):
  - `AutoModelForSpeechSeq2Seq` with `attn_implementation="sdpa"`, `bfloat16`, forced `language="gu", task="transcribe"`, `max_new_tokens=440` (prevents Gujarati BPE truncation), greedy decoding (`num_beams=1, do_sample=False`), 29.5s chunks with 0.5s overlap.
- **`Gemma4Adapter` (`gemma-4-E4B-it`)** ([`run_baselines_optimized.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/run_baselines_optimized.py#L488-L629)):
  - `AutoModelForMultimodalLM` in `bfloat16`, `device_map="auto"`, 28s chunks with 0.75s overlap, `max_new_tokens=256`, `do_sample=False`, `chunk_batch_size <= 8`.

---

## 2. `guj-asr-rl` Lessons & Prior Attempts

### 2.1 Training Data Filtering History & Why Step-6 Filtering Was Too Aggressive

1. **Train-split verification (`prepare_step6_sft_data.py`):**
   - [`prepare_step6_sft_data.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/prepare_step6_sft_data.py#L16-L62) verifies zero-leakage `train` splits (`google/fleurs` `gu_in/train-00000-of-00001.parquet` at pinned rev `fdd74f7c...`, `ai4bharat/Kathbath` `gujarati` `train`, `ai4bharat/IndicVoices` `gujarati` `train`) using `Audio(decode=False)`. Note that `ai4bharat/Shrutilipi` was **not** used in `guj-asr-rl`.
2. **Step-6 SFT (`train_step6_sft.py`) — Overly aggressive filtering:**
   - [`CuratedGujaratiSFTDataset`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/train_step6_sft.py#L64-L158) enforced `min_dur=1.5`s, `max_dur=20.0`s, `>= 2` words on FLEURS/Kathbath, and `>= 3` words on IndicVoices, while hard-capping samples to `max_fleurs=3145`, `max_kathbath=8000`, `max_indicvoices=10000` (~21k clips total out of ~286k available).
   - **Why it backfired:** Dropping all `<1.5s` clips and `<3`-word IndicVoices utterances completely starved the model of short conversational backchannels (`હા`, `હ`, `હમ`, `બરાબર`, `અચ્છા`). As documented in [`README.md`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/README.md#L44) and [`results/worst_100_entity_failures.csv`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/results/worst_100_entity_failures.csv#L1-L101), **91 of the 100 worst Gemma errors** against `indic-transcribe-core` were `<= 2`-word conversational backchannels where the model hallucinated conversational chatbot replies instead of emitting `<end_of_turn>` (e.g., `indicvoices_001629`: GT `"હા"`, Gemma `"હું તમને મદદ કરી શકું છું"` — **1200% CER**).
3. **Stage-2 SFT (`train_step7_stage2_sft.py`) — Speaking-rate filter + partial unfreezing:**
   - [`is_clean_speaking_rate`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/train_step7_stage2_sft.py#L92-L103) lowered the minimum duration to `0.32s` (`<= 20.0s`) and introduced chars/sec (CPS) bounds to reject untranscribed/corrupt outliers:
     - `duration_s < 1.5s`: `1 <= n_words <= 3`, `2 <= n_chars <= 22`, `2.5 <= cps <= 18.0`
     - `duration_s >= 1.5s`: `n_words >= 2`, `4.0 <= cps <= 21.0`
   - Combined with `3.0×` cross-entropy loss weighting on the final `<end_of_turn>` token for clips `< 2.0s` ([`compute_eos_weighted_loss`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/train_step7_stage2_sft.py#L465-L494)), waveform SpecAugment ([L224-L234](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/train_step7_stage2_sft.py#L224-L234)), and differential LRs (`audio_lr=1.5e-5` on `embed_audio` + top 4 `audio_tower` conformer layers; `llm_lr=8.0e-6` rank-16 LoRA).
   - **Remaining bottleneck:** Stage-2 still subsampled heavily (`max_short_iv=1200`, `max_regular_iv=12000`, `max_kathbath=12000`, `max_fleurs_repeats=2`) and only unfroze 4 conformer layers of a 4B VLM, reducing IndicVoices CER only from `9.27%` → `9.09%` (`p < 0.001`), still far behind `indic-transcribe-core` (`5.36%`) and `sravaani-1.0` (`7.31%`).

### 2.2 Observed Gujarati ASR Failure Modes

Across [`confirm_priority1_data.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/confirm_priority1_data.py#L16-L108), [`app_easy_inspector.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/app_easy_inspector.py#L67-L85), [L132-L324](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/app_easy_inspector.py#L132-L324), [`step5_gemma_zero.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/step5_gemma_zero.py#L31-L103), and [`results/worst_100_entity_failures.csv`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/results/worst_100_entity_failures.csv#L1-L101):

1. **Script drift:** Base `gemma-4-E4B-it` produced 3.6–4.6% script drift (English preambles, Devanagari/Hindi words, markdown). Crucially, **`sravaani-1.0` exhibits 17.3% script drift on IndicVoices** (`17.251%`, [`leaderboard.json`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/gujarati-asr-bench/results/harness/leaderboard.json#L358)) — likely from multilingual BPE token competition (Devanagari/Latin) on noisy/code-switched spontaneous speech.
2. **Short-clip fillers & spelling variants:** `IndicVoices` contains many 1–2 word backchannels with inconsistent orthographic conventions (`હા`, `હ`, `હમ`, `હમ્મ`, `હં`, `અચ્છા`, `બરાબર`, `જી`), causing high relative CER spikes.
3. **Spontaneous fast speech & acoustic degradation (IndicVoices):** Every model degrades sharply on IndicVoices (`indic-transcribe-core` 2.41 → 5.36% CER; `sravaani-1.0` 2.67 → 7.31% CER). [`app_easy_inspector.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/app_easy_inspector.py#L299-L301) explicitly tracks fast speech (`>= 3.5` words/sec) and noisy clips where both models score `>= 45%` CER.
4. **Matra (vowel sign) & anusvara (`ં`) swaps, plus space-split boundaries:** Consonants match while short/long vowel signs (`િ/ી`) or nasal dots (`ં`) differ, or compounds split/merge (`ઓમપ્રકાશ` vs `ઓમ પ્રકાશ`), tested in [`verify_hypotheses_a_and_d.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/verify_hypotheses_a_and_d.py#L51-L91).
5. **Rare entities & loanwords:** Analyzed via `word_freq <= 3, len >= 4` in [`confirm_priority1_data.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/confirm_priority1_data.py#L46-L86); glossary prompting (`gemma4_ctx_adapter.py`, `test_priority1_context_bias.py`) yielded no macro gain (Kathbath 4.38 → 4.30%, FLEURS 5.59 → 5.78%) and was an oracle probe.
6. **Repetition loops:** Observed in `whisper-small` (6.9–29.0%), `whisper-gujarati-small` (8.5% on IndicVoices), and `sravaani-1.0` (1.0% on IndicVoices).
7. **Evaluation caveats fixed in code:** Early Stage-2 online validation sampled benchmark splits (`--val-source benchmark`), now fixed to `train_holdout` ([`train_step7_stage2_sft.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/train_step7_stage2_sft.py#L570-L582)); `gemma4_ctx_adapter.py` fixed `(ds_len, row_index)` collision via `(dataset_key, row_index)` ([`README.md`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/README.md#L59-L61)).

### 2.3 Existing Reusable Scripts & Tools in `guj-asr-rl`

- **Data & failure analysis:** [`prepare_step6_sft_data.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/prepare_step6_sft_data.py), [`confirm_priority1_data.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/confirm_priority1_data.py), [`verify_hypotheses_a_and_d.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/verify_hypotheses_a_and_d.py) (train lexicon compound splitter/joiner + `<1.2s` `sravaani-1.0` router), [`test_priority1_context_bias.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/test_priority1_context_bias.py).
- **Interactive triage UIs:** [`inspect_failures.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/inspect_failures.py) (Gradio viewer over `results/worst_100_entity_failures.csv`), [`app_easy_inspector.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/app_easy_inspector.py) (Gradio error-triage studio with 0.65× slow-motion playback, phonetic transliteration, stage diffs, auto-diagnosis, and tagging).
- **Gemma training & decoding:** [`step5_gemma_zero.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/step5_gemma_zero.py), [`train_step6_sft.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/train_step6_sft.py), [`train_step7_stage2_sft.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/train_step7_stage2_sft.py), [`gemma4_ctx_adapter.py`](file:///Users/virajshah/.gemini/antigravity/brain/2ef4f283-fd6f-49ea-aeb0-83de0f179b17/scratch/repos/guj-asr-rl/gemma4_ctx_adapter.py).

---

## 3. Model & NVIDIA NeMo Primary Documentation

### 3.1 `ARTPARK-IISc/SraVaani-1.0` Architecture, Tokenizer & APIs

Primary sources: [HF Model Card (`ARTPARK-IISc/SraVaani-1.0`)](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0), [SraVaani 1.0 Paper (`arXiv:2608.08235`)](https://arxiv.org/abs/2608.08235), and [Official ARTPARK-IISc Fine-Tuning Guide](https://huggingface.co/blog/ARTPARK-IISc/fine-tune-sravaani-on-your-own-speech-data).

- **Architecture & size:** ~430M–458M parameters (~900 MB FP16 export), MIT license. Built on NVIDIA NeMo `EncDecHybridRNNTCTCBPEModel`:
  - **Encoder:** 17-layer **FastConformer** ($d_{\text{model}} = 1024$).
  - **Hybrid Decoder:** **TDT-CTC** (`pred_hidden = 640`, `joint_hidden = 640`), TDT duration vocabulary `{0, 1, 2, 3, 4}`, joint loss $\mathcal{L} = (1 - \lambda_{\text{CTC}})\mathcal{L}_{\text{TDT}} + \lambda_{\text{CTC}}\mathcal{L}_{\text{CTC}}$ with $\lambda_{\text{CTC}} = 0.3$.
- **Tokenizer:** **SentencePiece BPE** with **5,000 tokens** in SraVaani-1.0 (expanded to 16,384 in SraVaani-1.5), covering 65 Indian languages/dialects (including Gujarati) plus Latin tokens for code-switching.
- **Pretraining:** 3-stage from scratch: (1) SSL on ~31,255 hrs unlabelled VAANI speech (105 languages); (2) audio-image alignment on ~11.8M VAANI pairs (SigLIP contrastive loss); (3) SFT on ~31,263–31,270 hrs across 65 languages (24 datasets).
- **`AutoModel` vs `.nemo` / NeMo `EncDecHybridRNNTCTCBPEModel`:**
  - The HF inference repo packages TorchScript weights (`model-asr.fp16.ts`, `preproc.pt`) with custom wrappers (`modeling_sravaani.py`, `configuration_sravaani.py`, `processing_sravaani.py`), loaded via `AutoModel.from_pretrained("ARTPARK-IISc/SraVaani-1.0", trust_remote_code=True)` without NeMo installed, exposing `model.transcribe(paths, return_hypotheses=True)`.
  - Fine-tuning uses **NVIDIA NeMo** (`EncDecHybridRNNTCTCBPEModel` / `speech_to_text_hybrid_rnnt_ctc_bpe.py`), requiring `nemo_toolkit[asr,cu12]` or `[asr,cu13]` matched to the GPU CUDA driver so `numba-cuda` GPU kernels are available for TDT/RNN-T loss ([Fine-Tuning Blog](https://huggingface.co/blog/ARTPARK-IISc/fine-tune-sravaani-on-your-own-speech-data)).
- **TDT vs CTC decoding:** In NeMo `EncDecHybridRNNTCTCBPEModel`, inference defaults to the transducer (TDT/RNN-T) head and can be switched to the auxiliary CTC head via `model.change_decoding_strategy(decoding_cfg, decoder_type="ctc")` ([NeMo Hybrid ASR Docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html), [NeMo `hybrid_rnnt_ctc_models.py`](https://github.com/NVIDIA/NeMo/blob/main/nemo/collections/asr/models/hybrid_rnnt_ctc_models.py)).

### 3.2 NVIDIA NeMo Fine-Tuning & Decoding Primitives

- **Hybrid FastConformer-TDT Fine-Tuning:**
  - Script & model class: [`examples/asr/asr_hybrid_transducer_ctc/speech_to_text_hybrid_rnnt_ctc_bpe.py`](https://github.com/NVIDIA/NeMo/blob/main/examples/asr/asr_hybrid_transducer_ctc/speech_to_text_hybrid_rnnt_ctc_bpe.py) and [`nemo/collections/asr/models/hybrid_rnnt_ctc_models.py`](https://github.com/NVIDIA/NeMo/blob/main/nemo/collections/asr/models/hybrid_rnnt_ctc_models.py).
  - When loading/fine-tuning TDT checkpoints, config must preserve `tdt_durations`, `num_tdt_durations`, and `num_extra_outputs` in the joint network, and keep the pretrained SentencePiece BPE tokenizer aligned with the decoder heads unless reinitializing the heads ([NeMo ASR Configs / GitHub](https://github.com/NVIDIA/NeMo)).
- **Lhotse Dynamic Bucketing** ([NeMo Lhotse Dataloading Docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/datasets.html)):
  - Enable via `model.train_ds.use_lhotse: true` (supports `cuts_path` or tarred Lhotse Shar).
  - Key parameters: `batch_duration` (target cumulative audio seconds per GPU batch, e.g., 100–400s), `quadratic_duration` (quadratic length penalty for attention/Conformer memory stability; an utterance of length `quadratic_duration` counts double toward `batch_duration`), `num_buckets` (duration buckets trading off padding vs randomization), and `batch_ordering: "dynamic"`.
- **Differential Learning Rates / Optimizer Setup:**
  - NeMo's built-in `ModelPT` YAML `optim` block accepts only a single global `optim.lr`. Implementing differential LRs (e.g., lower LR for FastConformer `encoder`, higher LR for `decoder`/`joint`/`ctc_decoder`) requires subclassing the NeMo model and overriding `configure_optimizers()` to construct PyTorch `param_groups` (and explicitly logging each `param_groups[i]["lr"]`) ([NeMo GitHub](https://github.com/NVIDIA/NeMo)).
- **SpecAugment:**
  - Configured under `model.spec_augment` via `nemo.collections.asr.modules.SpectrogramAugmentation` with `freq_masks`, `freq_width`, `time_masks`, and `time_width` ([NeMo ASR Config Docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/configs.html)).
- **Beam Search, Shallow Fusion, KenLM, and NGPU-LM:**
  - Configured via `model.change_decoding_strategy(decoding_cfg, decoder_type=...)` or Hydra overrides (`rnnt_decoding` / `ctc_decoding`).
  - Traditional CPU KenLM beam search (`beam_alpha`, `beam_beta`) has high CPU overhead; NVIDIA recommends **NGPU-LM** (GPU-accelerated trie-based N-gram LM fusion), supported across **CTC, RNN-T, and TDT** with `strategy="greedy_batch"` (`allow_cuda_graphs=True`), `"beam_batch"`, or `"malsd_batch"`, configured via `ngram_lm_model` (`.nemo` / `.arpa`) and `ngram_lm_alpha` ([NeMo ASR Language Modeling Docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_language_modeling_and_customization.html)).
- **MWER / Discriminative Fine-Tuning:**
  - NVIDIA NeMo does **not** ship a turnkey built-in MWER loss trainer for TDT/RNN-T models (NeMo GitHub discussions note MWER sequence training complexity/cost compared to native RNN-T/TDT/CTC losses). References to `min_wer` in NeMo tutorials (e.g. `ASR_Confidence_Estimation.ipynb`) perform post-decoding confidence-threshold sweeping rather than MWER loss optimization ([NeMo Confidence Estimation Tutorial](https://github.com/NVIDIA/NeMo/blob/main/tutorials/asr/ASR_Confidence_Estimation.ipynb)).

---

## 4. The 4 Gujarati Training Datasets

| Dataset (HF ID & Config) | Official Splits | Approximate Gujarati Size / Counts | Audio Format & Sample Rate | Speaker IDs | Text Conventions (Script / Punctuation / Digits) |
|---|---|---|---|---|---|
| **`google/fleurs`** (`gu_in`) | `train`, `validation`, `test` | ~10–12 hrs total across splits (~4,580 train rows reported on HF viewer; `guj-asr-rl` filtered `3,145` train; benchmark `test` = `1,000` rows) | 16 kHz mono WAV / Parquet embedded (`num_samples`, `audio`) | Yes (`speaker_id`, `gender`) | `raw_transcription` preserves casing, punctuation, and digits; `transcription` is normalized/stripped ([HF `google/fleurs`](https://huggingface.co/datasets/google/fleurs)) |
| **`ai4bharat/Kathbath`** (`gujarati`) | `train`, `valid` (2,905 rows), `test_known`, `test_unknown` *(speaker-disjoint across train/valid/test_unknown)* | **129.3 hrs** clean (+ ~65.1 hrs noisy), 79 speakers (44M / 35F) | Raw `.m4a` / HF `Audio`; standardized to **16 kHz mono** in ASR pipelines | Yes (speaker ID & gender in metadata/filenames) | Native Gujarati script (`text` column), read narrative/conversational prompts ([HF `ai4bharat/Kathbath`](https://huggingface.co/datasets/ai4bharat/Kathbath), [IndicSUPERB](https://github.com/AI4Bharat/IndicSUPERB)) |
| **`ai4bharat/IndicVoices`** (`gujarati`, *gated*) | `train` (**216,331** rows), `valid` (**2,970** raw / 2,968 eval), `test` *(speaker-disjoint)* | Largest Gujarati split by utterance count (`216,331` train rows); total transcribed corpus spans 11.2K+ hrs across 22 languages *(exact Gujarati-only total hours not published on HF card summary)* | Crowdsourced / varied mics; standardized to **16 kHz mono** | Yes (`speaker_id`, plus `gender`, `age_group`, `district`, `state`, `scenario`) | Native Gujarati orthography in `text` / `normalized`; `verbatim` keeps spoken forms/backchannels (`હા`, `હમ`, `બરાબર`) ([HF `ai4bharat/IndicVoices`](https://huggingface.co/datasets/ai4bharat/IndicVoices)) |
| **`ai4bharat/Shrutilipi`** (`gujarati`, *gated*) | `train`, `validation`/`val`, `test` | Broadcast news corpus (>6,400 hrs across 12 languages); standard Gujarati training subset in AI4Bharat ASR benchmarks is **150 hrs** (+ 2 hr val/eval) | **16 kHz mono** | No speaker IDs documented in HF schema (`audio`, `text`, `score` 0–100 alignment confidence, `language`) | Native Gujarati script mined from All India Radio PDF news bulletins; retains source punctuation and digits before ITN/normalization ([HF `ai4bharat/Shrutilipi`](https://huggingface.co/datasets/ai4bharat/Shrutilipi), [Shrutilipi Paper](https://arxiv.org/abs/2212.08448)) |

---

## 5. Strategic Implications for Beating 4.26% Macro CER

1. **Closing the `indic-transcribe-core` gap (`4.26%` vs `sravaani-1.0` `5.12%`):** `sravaani-1.0` is already within **0.35 CER** on FLEURS and **0.26 CER** on Kathbath; **75%+ of its macro deficit comes from IndicVoices** (`7.31%` vs `5.36%`), driven heavily by **17.3% script drift** and spontaneous-speech errors.
2. **Preserve short utterances (`0.32–1.5s`) and normalized targets:** Do *not* repeat `train_step6_sft.py`'s `>=1.5s` / `>=3`-word filter; use `gu-normalizer/1` (`NFC`, ZWJ/ZWNJ stripped, ASCII digits, space-normalized punctuation) consistently or account for script/punctuation conventions when training on `Shrutilipi` + `IndicVoices` + `Kathbath` + `FLEURS`.
3. **Script-constrained / NGPU-LM decoding on TDT/CTC:** Combining Gujarati-only fine-tuning of a FastConformer TDT-CTC model (or `SraVaani-1.0` via NeMo) with Gujarati N-gram NGPU-LM shallow fusion (`ngram_lm_model`, `ngram_lm_alpha`) and script constraints directly targets `sravaani-1.0`'s 17.3% script drift and rare-word errors on IndicVoices.
