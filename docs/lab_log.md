# Lab Log — Gujarati ASR (`SraVaani-1.0` SOTA Sprint)

Target to beat on `virajsh4h/gujarati-asr-bench` (6,873 utterances):
- `indic-transcribe-core` (`bodhan`): **4.26% Macro CER** / **14.58% Macro WER** (FLEURS 5.01%, IndicVoices 5.36%, Kathbath 2.41%)
- `sravaani-1.0` zero-shot: **5.12% Macro CER** / **17.01% Macro WER** (FLEURS 5.37%, IndicVoices 7.31%, Kathbath 2.67%)

Hardware: WSL2 Ubuntu 24.04, RTX 5070 Laptop (`sm_120`, 8,151 MiB total, ~5.71 GB free VRAM), CUDA 13.2, NeMo 2.7.1 (`0067857`).

---

## Data Build (`data/full_manifest`)

Eval firewall (`data/eval_firewall.json`):
- Blocked speakers: **327** (`indicvoices`: 307, `kathbath`: 20)
- Blocked FLEURS prompt IDs: **349**
- Blocked `>=3`-word normalized texts: **5,691**

### `fleurs` (done)
- `fleurs/train`: `2,387` kept, `742` dropped (`unk_token`), `16` dropped (`too long!`), `0` firewall drops (total `3,145`).
- `fleurs/validation -> dev`: `370` kept, `60` dropped (`unk_token`), `2` dropped (`too long!`) (total `432`).

### `indicvoices` (done)
- Total seen: **`216,331`** (matches `quantify.py`)
- `kept:train`: **`163,068`**
- `kept:dev`: **`600`** (capped, speaker-disjoint)
- **`drop:firewall`: `51,573` (`23.84%`!)** — real leakage blocked from official `IndicVoices/train` vs `valid`
- `skip:dev_overflow`: `221` (extra clips from dev speakers, kept disjoint)
- Hygiene drops: **`869` (`0.40%`)** — `cps_too_low`: 532, `too long!`: 329, `too short!`: 3, `align_u_gt_t`: 2, `too quiet // silent!`: 2, `cps_too_high`: 1.

### `kathbath` (done)
- Total seen: **`66,865`** (matches `quantify.py`)
- `kept:train`: **`32,624`**
- `kept:dev`: **`600`** (capped, speaker-disjoint!)
- **`drop:firewall`: `26,501` (`39.63%`!)**
- `skip:dev_overflow`: `7,139` (heavy-recording dev speakers kept disjoint)
- Hygiene drops: **`1`** (`unk_token`: 1).

### Combined 3-Domain Clean Dataset (ready for Run 0/1/2)
- **Train:** `2,387` (`fleurs`) + `163,068` (`indicvoices`) + `32,624` (`kathbath`) = **`198,079` clips**
- **Dev (speaker-disjoint):** `370` (`fleurs`) + `600` (`indicvoices`) + `600` (`kathbath`) = **`1,570` clips**
- *(`shrutilipi` stopped/skipped for Runs 0–2; only add in Run 3 if diagnostics justify it.)*

---

## Sanity Checks (all green)
- **Model anatomy (`sravaani_anatomy.log`):** `448.75M` total (`encoder`: `432.87M`, `17` layers; `decoder`: `6.48M`; `joint`: `4.28M`; `ctc_decoder`: `5.13M`; `15.88M` trainable when frozen). `vocab_size=5000`, `joint=5006` (`blank_idx=5000`, 5 durations `[0,1,2,3,4]`), `ctc_loss_weight=0.3`, `fuse_loss_wer=true`.
- **VRAM load rule:** `restore_from(..., map_location="cpu")` + `gc.collect()` avoids the `3.63 GB` duplicate GPU copy spike (`1.838 GB` live fp32).
- **Manual 1-clip overfit (`scripts/overfit.py`, `lr=1e-4`, `clip_grad_norm_=1.0`):** `ctc`: `0.6532 -> 0.0258`, `tdt`: `1.5897 -> 0.920012` (exact `46 x 0.02 = 0.9200` `sigma` floor!), `peak VRAM: 2.17 GB`. Caught `omega=0.1` RNN-T branch flips spiking grads up to `971.90` cleanly clipped.
- **Lightning `bf16-mixed` overfit (`runs/smoke_bf16`, `overfit_batches=2`, 40 steps):** `CosineAnnealing` warmed `3e-5 -> 1e-4 -> ~1e-6`, `train_rnnt_loss`: `18.50 -> 1.38`, `train_ctc_loss`: `22.02 -> 7.67`, `train_loss`: `19.56 -> 3.27`, zero NaNs/infs.

---

## Experiment Runs

| Run | Mode / Key Change | Data | `fleurs` CER | `indicvoices` CER (Drift %) | `kathbath` CER | Macro CER | Notes |
|---|---|---|---|---|---|---|---|
| Run 0 | Zero-shot baseline (full 3 devs) | `dev_fleurs`, `dev_indicvoices`, `dev_kathbath` | **3.27%** (0.00% drift) | **4.99%** (**12.67%** drift, 76/600) | **3.03%** (0.00% drift) | **3.76%** (3-ds) | `logs/run0_eval.log`; RTF `0.0037 / 0.0042 / 0.0031` on RTX 5070. Note: filtered dev is ONLY for Run 0/1/2 comparison, NOT benchmark claims! |
| Run 1 (0.5 ep) | `frozen` (15.88M), `lr=2e-4`, `bs=8x4`, `fbs=1` | 3 datasets (`195,338` <=20s) | **3.53%** (0.00% drift, `+0.26`) | **4.09%** (**0.00% drift, 0/600!**, `-0.90`) | **3.30%** (0.00% drift, `+0.27`) | **3.64%** (`-0.12`) | OOM'd at step `12,277` (68 batches after 0.5 ep ckpt save!). `ep0_half.nemo` saved from `sravaani-epoch=00-val_wer=0.1495.ckpt`; `logs/run1_half_eval.log`. **Script drift completely eliminated (`76/600 -> 0/600`).** Ready to pivot to Run 2 (`top8`) from `ep0_half.nemo`! |
| Run 2 (`best.nemo`) | `top8` (layers 9–16 + heads, `217.5M`), `AdamW8bit`, `lr=5e-5`, `bs=2x16`, `fbs=1`, `max_dur=12.0`, 1 ep | `5x` FLEURS / `2x` Kathbath / `1x` IndicVoices (`208,924` clips) | **3.32%** (**4.59% drift!**, 14 LATIN, 2 KN, 1 TE) | **4.10%** (**0.00% drift!**) | **3.22%** (0.00% drift) | **3.55%** (`-0.21`) | Completed in `5h 34m` @ `5.21 it/s` (`logs/run2_best_eval.log`). `val_wer`: `16.03% -> 15.33% -> 14.86% -> 14.29%` (`val_wer_ctc`: `18.15% -> 17.54% -> 16.61% -> 15.81%`, still falling steeply!). Pure matra/space errors: FLEURS `54/21` (`17.1%` matra), IndicVoices `76/23` (`22.1%`), Kathbath `117/23` (`28.4%`!). **CAUGHT 2 DATA LANDMINES:** (1) `train_fleurs.jsonl` has **`83` `LATIN` rows** (upsampled `5x` = 415 copies, e.g. `riseંચાઇવાળા`, `npws`) teaching Latin acronym output (`ai`, `fic`, `nhk`, `npডs`); (2) `train_indicvoices.jsonl` has **`566` rows** containing literal English `"unintelligible"`. **Diagnosed LR shock** (`14.95% -> 16.03%` at `lr=5e-5`) + noisy `bs=2` BatchNorm stats. |
| Run 3 (`best.nemo`) | `top8` from **`ep0_half.nemo`**, `AdamW8bit`, **`lr=1.5e-5`**, `BatchNorm` locked `.eval()` + `top8` Dropout ON, `bs=2x16`, `fbs=1`, `max_dur=12.0`, 1 ep (resumed 75%->100%) | Clean Gujarati-only (`train_*_clean.jsonl`): `3x` FLEURS (`5,343`, 2.6%) / `2x` Kathbath (`65,118`, 31.8%) / `1x` IndicVoices (`134,215`, 65.6%) = `204,676` clips (`312.96 hrs`) | **3.15%** (`0.00%` drift, `-0.12` vs Run 0) | **3.85%** (**`0.00%` drift**, `0/600`, `-1.14` vs Run 0) | **3.06%** (`0.00%` drift, `+0.03` vs Run 0) | **3.35%** (`-0.41` vs Run 0) | `logs/run3_clean_top8.log` (0->96%, stopped silently) + `logs/run3_clean_top8_resume.log` (75%->100%, `1h 28m`, `lr=3.05e-6 -> 7.5e-7`). **`val_wer`: `14.46% -> 14.14% -> 14.07% -> 13.90%`** (`val_wer_ctc`: `15.75% -> 15.50% -> 15.33% -> 15.24%`). **NO LR shock!** Exported `best.nemo` directly from `sravaani-epoch=00-val_wer=0.1390.ckpt` (deleted bogus 1-batch startup-val `0.1000.ckpt` from Lightning 2.4.0 mid-epoch resume). `logs/run3_best_eval.log`; RTF `0.0038 / 0.0045 / 0.0036`. Pure matra/space errors: FLEURS `62/21` (`19.3%` matra), IndicVoices `77/23` (`22.7%`), Kathbath `129/30` (`31.2%`). |
| **Run 3 + WiSE-FT (`best_wiseft.nemo`)** | `full_vs_r0` (`0.25 * Run0 + 0.75 * Run3`, greedy, no LM) | Zero-training weight soup (`scripts/sweep_wiseft.py`) | **3.15%** (`0.00%` drift) | **3.80%** (`0.00%` drift) | **3.00%** (`0.00%` drift) | **3.318%** (`-0.035` vs Run 3, `-0.445` vs Run 0) | `logs/wiseft_sweep.log`, `logs/wiseft_fine.log`. Drift cliff starts at `full_vs_r0 alpha=0.30` (`4/600` IV drift). `top8_vs_r1 alpha=0.75` (`top8_a075.nemo`, `0%` Run 0 head weight) scored `3.322%` (`3.13 / 3.82 / 3.02`, `0` drift). |
| **Run 4 (+ 8-gram NGPU-LM, WINNER)** | `best_wiseft.nemo` + `guj_bpe8_clean.nemo` (**MKN 8-gram**), `malsd_batch`, `beam=8`, `alpha=0.10`, `lm_weighted_full` | Zero-training LM shallow fusion (`scripts/build_bpe_lm.py`, `scripts/sweep_ngpu_lm.py`) | **3.02%** (`0.00%` drift, `-0.25` vs Run 0) | **3.78%** (`strict=3.79%`, `0.00%` drift, `-1.21` vs Run 0) | **2.96%** (`0.00%` drift, `-0.07` vs Run 0) | **3.257%** (`strict=3.260%`, **`-0.506` vs Run 0!**) | `logs/ngpu_lm8_sweep.log`, `runs/run4_ngpu_lm/winner_config.json`. **RTF `0.0046`** (~217x real-time, ~17x faster than `bodhan` ~`0.078`). Space-only errors `78 -> 69` (`-11.5%`). Outperformed pure Run 3 + LM (`3.299%`) and `top8_a075` + LM (`3.294%`) across all 3 dev sets. |

---

## Zero-Training Improvements (WiSE-FT + NGPU-LM)

*(All numbers below are strictly on internal `dev_*.jsonl`, 1,570 clips. Blind `virajsh4h/gujarati-asr-bench` 6,873-clip exam has **NOT** been run yet.)*

### Weight-Delta Audit (`Run 0` vs `Run 1` vs `Run 3`)
- `encoder` layers `0..8` + `pre_encode` + `pos_enc`: bit-exact equal (`Run 0 == Run 1 == Run 3`).
- `encoder` layers `9..16`: bit-exact equal (`Run 0 == Run 1`); `|R3-R1|` L2 = `9.5930` (`max=0.010849`).
- All `51` `BatchNorm` buffers: bit-exact equal (`Run 0 == Run 1 == Run 3`).
- Heads L2 deltas: `decoder` `|R1-R0|=16.02` / `|R3-R1|=1.82`, `joint` `41.85` / `2.67`, `ctc_decoder` `46.68` / `1.59`.

### WiSE-FT Sweep (`scripts/sweep_wiseft.py`, `scripts/sweep_wiseft_fine.py`, greedy, no LM)
- **`top8_vs_r1`** (keeps Run 3 heads intact; `0%` Run 0 head weight):
  - `1.00`: `3.15 / 3.85 / 3.06` → `3.353%` (`drift=0`)
  - `0.95`: `3.14 / 3.83 / 3.06` → `3.341%` (`drift=0`)
  - `0.90`: `3.15 / 3.78 / 3.05` → `3.325%` (`drift=0`)
  - `0.85`: `3.17 / 3.77 / 3.05` → `3.330%` (`drift=0`)
  - `0.80`: `3.15 / 3.81 / 3.04` → `3.335%` (`drift=0`)
  - **`0.75`**: `3.13 / 3.82 / 3.02` → **`3.322%`** (`drift=0`, saved as `runs/run3_wiseft/top8_a075.nemo`)
  - `0.70`: `3.13 / 3.82 / 3.04` → `3.327%` (`drift=0`)
  - `0.65`: `3.16 / 3.83 / 3.05` → `3.345%` (`drift=0`)
  - `0.60`: `3.13 / 3.83 / 3.05` → `3.340%` (`drift=0`)
  - `0.50`: `3.14 / 3.87 / 3.07` → `3.360%` (`drift=0`)
  - `0.00` (Run 1/0 encoder + Run 3 heads): `3.28 / 4.02 / 3.17` → `3.488%` (`drift=0`, confirms Run 3 encoder helped `-0.135 pp`)
- **`full_vs_r1`** (`0.90 / 0.85 / 0.75`): `3.339% / 3.339% / 3.352%` (`drift=0`)
- **`full_vs_r0`** (`base = Run 0`, `ft = Run 3`):
  - `0.90`: `3.14 / 3.77 / 3.07` → `3.324%` (`drift=0`)
  - `0.85`: `3.16 / 3.77 / 3.05` → `3.328%` (`drift=0`)
  - **`0.75`**: `3.15 / 3.80 / 3.00` → **`3.318%`** (`drift=0`, saved as `runs/run3_wiseft/best_wiseft.nemo`; `0.45` above drift cliff)
  - `0.70`: `3.16 / 3.80 / 3.01` → `3.321%` (`drift=0`)
  - `0.65`: `3.16 / 3.80 / 3.04` → `3.330%` (`drift=0`)
  - `0.60`: `3.15 / 3.81 / 3.04` → `3.331%` (`drift=0`)
  - `0.50`: `3.16 / 3.77 / 3.01` → `3.313%` (`drift=0`, skipped: only `-0.005 pp` vs `0.75` while much closer to drift cliff)
  - `0.40`: `3.17 / 3.80 / 3.00` → `3.326%` (`drift=0`)
  - **`0.30`**: `3.24 / 3.85 / 3.02` → `3.369%` (**`drift=4` on IndicVoices — drift cliff onset!**)

### Gujarati BPE Modified Kneser-Ney LM Build (`scripts/build_bpe_lm.py`)
- Corpus: deduplicated `train_{fleurs,kathbath,indicvoices}_clean.jsonl` = **`171,346` unique utterances (`9.50M` BPE tokens, `26,084` duplicates skipped, `0` firewall hits, `0` non-Gujarati, `0` `<unk>`)**.
- Tokenizer coverage: **`146`** unique Gujarati SentencePiece tokens (`0` unseen Gujarati tokens in any dev set; `dev_fleurs` has `33` Latin-acronym tokens, `dev_indicvoices` has `16` `[unintelligible]` tokens, `dev_kathbath` has `0`).
- Firewall note: `train_clean` has **`0`** hits in `data/eval_firewall.json["blocked_texts_ge3"]`. Internal `dev_indicvoices` had `7/600` `>=3`-word prompt repeats against `train_clean` (all sweeps below report **`strict` IV** excluding those 7 clips; `dev_fleurs` and `dev_kathbath` had `0`).
- Built with exact Interpolated Modified Kneser-Ney (Chen & Goodman 1998) + NeMo `DEFAULT_TOKEN_OFFSET=100` + `unk_mass=1e-6`, verified `prob_sum=1.000000` in NeMo `NGramGPULanguageModel`:
  - **`data/lm/guj_bpe6_clean.nemo`** (`91M`, `80.9s` build + `22.3s` compile): `2,980,414` n-grams (`min_counts=[1,1,1,2,2,2]`; `{1:149, 2:14414, 3:317651, 4:704355, 5:972223, 6:971622}`).
  - **`data/lm/guj_bpe8_clean.nemo`** (`153M`, `148.3s` build + `36.9s` compile): `4,440,573` n-grams (`min_counts=[1,1,1,2,2,2,2,2]`; `{..., 7:822501, 8:637658}`).

### NGPU-LM Sweep Highlights (`logs/ngpu_lm6_sweep.log`, `logs/ngpu_lm8_sweep.log`, `logs/ngpu_lm8_crosscheck.log`)
- All rows below have **`0` script drift** on `dev_*.jsonl` (`TRITON_CACHE_DIR=/tmp/triton_cache` on RTX 5070 `sm_120`):
  - `best_wiseft` + `bpe6` `greedy_batch` (`a=0.00 → 0.15`): `3.322% → 3.292%` (`strict=3.296%`, `RTF=0.0036`)
  - `best_wiseft` + `bpe6` `malsd_batch` `b=4` (`a=0.00 → 0.15`): `3.317% → 3.265%` (`strict=3.269%`, `F=3.01 / IV=3.81 / KB=2.98`, `RTF=0.0043`)
  - `best_wiseft` + `bpe6` `malsd_batch` `b=8` (`a=0.12`): `3.261%` (`strict=3.265%`, `F=3.01 / IV=3.82 / KB=2.95`, `RTF=0.0046`)
  - `best_wiseft` + `bpe8` `malsd_batch` `b=4` (`a=0.10`): `3.268%` (`strict=3.272%`, `F=3.04 / IV=3.76 / KB=3.00`, `RTF=0.0044`)
  - **`best_wiseft` + `bpe8` `malsd_batch` `b=8` (`a=0.10`, `lm_weighted_full`)**: **`3.257%` (`strict=3.260%`, `F=3.02 / IV=3.78 / KB=2.96`, `matra=262 / space=69`, `RTF=0.0046`)** — **winner (`runs/run4_ngpu_lm/winner_config.json`)**.
  - `best_wiseft` + `bpe8` `malsd_batch` `b=8` (`a=0.10`, `no_score`): `3.259%` (`strict=3.263%`, `RTF=0.0046`).
- **3-checkpoint cross-check (`bpe8`, `malsd_batch b=8`, `a=0.10`):**
  - Pure `Run 3` (`best.nemo`): `3.299%` (`strict=3.303%`, `F=3.06 / IV=3.84 / KB=2.99`, `matra=274 / space=70`)
  - `top8_a075.nemo` (`top8_vs_r1 a=0.75`): `3.294%` (`strict=3.298%`, `F=3.05 / IV=3.83 / KB=3.00`, `matra=265 / space=75`; `a=0.12`: `3.286%`)
  - **`best_wiseft.nemo` (`full_vs_r0 a=0.75`)**: **`3.257%`** (`strict=3.260%`, `F=3.02 / IV=3.78 / KB=2.96`, `matra=262 / space=69`) — `25%` Run 0 head blend improved matra calibration by `-12` vs pure Run 3 while keeping `0` drift with the 8-gram LM!

*(Note: Watch `full_vs_r0 a=0.75` drift count carefully on the blind 6,873-clip `gujarati-asr-bench` once executed; `top8_a075.nemo` is saved as a zero-Run-0-head-weight fallback.)*

---

## Blind Final Exam (`virajsh4h/gujarati-asr-bench`, 6,873 utterances)

Single pre-committed winner (`runs/run4_ngpu_lm/winner_config.json`: `best_wiseft.nemo` = `0.25*Run0 + 0.75*Run3`, `data/lm/guj_bpe8_clean.nemo`, `malsd_batch`, `beam=8`, `alpha=0.10`, `lm_weighted_full`). Zero tuning, zero alternate checkpoints run.
- **Data alignment:** `6,873/6,873` (`fleurs/test=1,000`, `indicvoices/valid=2,968`, `kathbath/valid=2,905`), `0` missing, `0` `reference_raw` diffs, `max_duration_diff=0.000000s`.
- **0-leakage audit (`runs/run4_ngpu_lm/blind_bench/leakage_audit.json`):** `0` `speaker_id` overlaps (F/IV/KB), `0` `fleurs` prompt ID overlaps, `0` `>=3`-word normalized text overlaps across `train_clean`, `train_raw_run1`, `dev_internal`, and `lm_corpus_dedup`, `0` exact audio SHA hits (15,683 hashed incl. all `dev` & exact-length `<3`-word matches).
- **Harness parity (stored CSV norm):** `bodhan` `4.2611% / 14.5836%` (PASS), `sravaani` `5.1155% / 17.0143%` (PASS). **Repo `gu_normalizer.py` rescore** (all 3 models scored identically; 9 tiny `reference_norm` snapshot diffs: 8 FLEURS `:`/visarga + 1 KB nukta):

| Model | `FLEURS` CER / WER | `INDICVOICES` CER / WER | `KATHBATH` CER / WER | **Macro CER** | **Macro WER** | Script Drift |
|---|---:|---:|---:|---:|---:|---:|
| `indic-transcribe-core` (`bodhan`) | `5.01% / 15.90%` | `5.36% / 15.88%` | `2.41% / 12.00%` | **4.26%** (`4.2616%`) | **14.59%** (`14.5924%`) | `0` (`0.00%`) |
| **`sravaani-run4-wiseft-bpe8`** | **`5.23% / 16.55%`** | **`5.74% / 16.80%`** | **`2.50% / 11.91%`** | **`4.49%` (`4.4901%`)** | **`15.09%` (`15.0862%`)** | **`0` (`0.00%`)** |
| `sravaani-1.0` zero-shot | `5.37% / 17.39%` | `7.31% / 20.95%` | `2.67% / 12.73%` | `5.12%` (`5.1160%`) | `17.02%` (`17.0229%`) | `514` (`7.48%`) |

- **Gap closed vs zero-shot `sravaani-1.0` -> `bodhan`:** **`73.26%` of Macro CER gap**, **`79.68%` of Macro WER gap**.
- **Paired bootstrap (10,000 resamples, seed=42, `Δ = run4 - baseline`):**
  - vs `sravaani-1.0`: Macro CER **`-0.6259 pp`** (`[-0.6996, -0.5542]`, `p<0.0002`); Macro WER **`-1.9367 pp`** (`[-2.1384, -1.7333]`, `p<0.0002`). Significant on every single dataset.
  - vs `bodhan`: Macro CER **`+0.2285 pp`** (`[+0.1680, +0.2875]`, `p<0.0002`); Macro WER **`+0.4938 pp`** (`[+0.2907, +0.6939]`, `p<0.0002`). **Kathbath WER:** `-0.0908 pp` (`11.91%` vs `12.00%`, `p=0.565`, statistical tie).
- **Hard drift & diagnostic slices:**
  - IndicVoices 512 drift rows: `run4` **`20.95%` CER / `38.51%` WER / `0` drift** vs `bodhan` `23.03% / 40.45%` (**`-2.08 pp` CER ahead of `bodhan`!**) vs `sravaani` `93.30% / 162.75%`.
  - IndicVoices 2,456 non-drift rows: `run4` `5.49% / 16.30%` vs `bodhan` `5.06% / 15.31%` vs `sravaani` `5.87% / 17.69%`.
  - FLEURS digits (`n=214`): `run4` **`12.46%`** vs `bodhan` `12.53%` vs `sravaani` `12.64%` (none of the 3 models emit digits). FLEURS Latin (`n=51`): `run4` **`18.34%`** vs `bodhan` `18.47%` vs `sravaani` `18.62%`.
  - **Empty outputs:** `3/6,873` (`<1s` IndicVoices backchannels); `<unk>`: `0`; non-Gujarati chars: `0`.
  - **Speed (RTX 5070 Laptop, `bs=8`, length-sorted):** **`RTF=0.00365`** (`169.97s` for `46,527.91s` audio, peak VRAM `3.25 GB`). *(Note: leaderboard baseline RTFs were measured on A100 80GB.)*
- **Artifacts:** `runs/run4_ngpu_lm/blind_bench/{sravaani_run4_wiseft_bpe8.csv,leakage_audit.json,summary.json,timing.json}`, `logs/blind_bench_run4.log`.

---

## Run 5 Vast.ai Prep & Upgraded 8-Gram Mega LM (`branch: run5-full17-25s`)

*(Prep done on laptop for \$0.00 before renting any GPU. Blind `gujarati-asr-bench` NOT re-run yet — saved for finalized Run 5 winner!)*

### Trainer & Vast.ai Script Upgrades (`Critic 1: PASS`)
- **`src/guj_asr/train_sravaani.py`:**
  - `os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")`.
  - `--mode full17` (all 17 encoder layers + `pre_encode` + `pos_enc` + heads = `448.75M / 448.75M`) + `--low-lr-mult 0.25` via custom `RatioPreservingCosineAnnealing` (NeMo's `CosineAnnealing` collapsed the `0.25x` ratio toward scalar `min_lr`; verified exact `ratio=0.250000` at steps `0, 1, 4` and resume `state_dict` parity).
  - `lock_encoder_bn_and_keep_dropout()`: locks all `17/17` encoder `_BatchNorm` layers to `.eval()` while keeping `69/69` encoder (`71/71` model) `Dropout` layers in `.train()`.
  - `FullValModelCheckpoint`: blocks partial-val saves/poisoned `best` updates (Lightning 2.4.0 mid-epoch resume bug), refuses blind `best.nemo` auto-export on `--resume-ckpt` (exports `best_full_val.nemo` only from verified full-val passes), unambiguous `sravaani-{epoch:02d}-{step:07d}-{val_wer:.4f}.ckpt` filenames, optional `--every-n-train-steps`, `--save-top-k -1`, `--val-check-interval 0.5`, `--empty-cache-every 0` (always empties cache in `on_validation_end`).
  - `sync_fused_batch_size()`: syncs both runtime `model.joint.fused_batch_size` and `model.cfg.joint.fused_batch_size` (`hparams.yaml` verified `fused_batch_size: 1`).
- **Measured real worst-case `(T, U)` (`scripts/measure_max_tu.py`, `runs/run5_prep/max_tu_report.json`):**
  - `<= 12.0s`: `168,555` train clips (`249.30 hrs`), `max_T=151`, `max_U=147`, `max_TU=21,900`.
  - `<= 25.0s`: **`197,430` train clips (`375.68 hrs`, `+28,875` clips / `+126.38 hrs` unique recovered!)**, `max_T=313`, `max_U=254`, `max_TU=74,115` (`indicvoices_024798.flac` `24.352s, U=243`; `indicvoices_041117.flac` `22.813s, U=254`).
  - Exact unique hours dropped by 12s cap: `indicvoices` `124.03 hrs` (`39.5%`), `fleurs` `2.12 hrs` (`33.6%`), `kathbath` `0.23 hrs` (`0.4%`).
- **`scripts/vram_gate.py`:** 3-step worst-case gate (`max_shape`, `max_shape_wer` w/ `compute_wer=True`, `frag_0.85x`), gating on `peak_reserved <= total_vram_gb - 3.5 GiB`. Local smoke (`bs=1, 6.0s, U=80`): **PASS** (`peak_alloc=4.30 GiB`, `peak_reserved=4.56 GiB`).
- **`scripts/run_vast.sh`:** 6-stage `set -euo pipefail` launcher (hardware/disk>=95GB/`/dev/shm`/tmux check; CUDA-safe pip install excluding all 22 `torch`/`torchvision`/`torchaudio`/`triton`/`nvidia-*`/`cuda-*` lines + `--extra-index-url cu132` + `AdamW8bit uint8` check; `hf download` + `SHA256SUMS.txt` + `.extracted_ok` + `__DATA_ROOT__` full-manifest rewrite & verify + `checkpoints/run3_best.nemo`; `vram_gate.py` w/ `bs=4` fallback; Run 5 training; private HF per-file retry upload w/ `is_mutable` guard + remote byte-size verify + DESTROY warning).
- **Portability:** `sweep_wiseft_fine.py` & `bench_eval/run_blind_eval.py` use relative `REPO_ROOT` + `argparse` (zero `/home/meghm` paths); `sweep_wiseft.py` adds `scope="full17"`. Local dry run (`logs/smoke_full17_dryrun.log`): `0` NaNs, `ratio=0.250000`, `BN locked 17/17`, `Dropout 69/69`, `24/24` repo pytest passed (`tests/test_hygiene.py`, `test_manifest.py`, `test_train_sravaani.py`, `test_build_bpe_lm.py`).

### Upgraded 8-Gram Mega LM (`scripts/build_bpe_lm.py`, `Critic 2: PASS`)
- **Bugs caught & fixed:**
  1. Firewall check now uses `normalize_for_firewall()` (`guj_asr.manifest`) instead of `clean_text()`.
  2. Removed old `bo <= 1.0` clamp (which left `1,352,872` clamped entries and `sum=0.9394` in `guj_bpe8_clean.arpa`); `max_abs_err` dropped to **`0.000002`** across all 8 orders (`bo_gt1_checked=325`).
  3. Added NFKC + Unicode `cat.startswith("N")` rejection (caught 5 `Nl` Roman-numeral lines `Ⅰ/Ⅲ/Ⅴ/Ⅹ/Ⅺ` in `sangraha_verified_gu` that leaked `I/V/X` via SentencePiece NFKC!) + `verify_pure_gujarati_unigrams()` guard.
  4. Patched hardcoded `use_triton=False` → `use_triton=True` at `build_bpe_lm.py:1909`.
- **Clean external text corpus (`data/lm/external_text/guj_ext_clean.txt`, `272.93 MB`):**
  - `wikimedia/wikipedia` (`20231101.gu`): `272,822` sents / `3.43M` words (`fw_drop=718`)
  - `ai4bharat/IndicCorpV2` (`guj_Gujr`): `765,208` sents / `10.00M` words (`fw_drop=49`)
  - `ai4bharat/sangraha` (`verified/guj`): `391,423` sents / `5.00M` words (`fw_drop=8`)
  - Post-audit stripped `14` `dev_kathbath` overlaps + `5` `Nl` Roman-numeral lines → **`1,429,434` external sents (`18,431,403` words, `69,438,131` toks, `0` fw hits, `0` dev hits)**.
  - Combined w/ `train_*_clean.jsonl` + `train_shrutilipi.jsonl.tmp` (`187,441` sents, `3.23M` words, `10.55M` toks): **`1,616,875` unique sents, `79,983,174` tokens** (`7.6×` larger).
- **`data/lm/guj_bpe8_mega.{arpa,nemo}`** (`329.96 MB` / `307.60 MB`, `50/50` mix `in_dom + pooled`, **`ngram 1=149` pure Gujarati**, `8,881,526` total n-grams):
  - Mean dev BPE PPL: `8.4794` (`bpe8_clean`) → **`7.2564` (`-14.4%`)** (`F: 9.55 -> 7.89`, `KB: 8.76 -> 6.83`, `IV: 7.13 -> 7.04`).
- **GPU `NGPU-LM` eval on `best_wiseft.nemo` (`malsd_batch b=8`, `use_triton=True`, `logs/ngpu_lm8_mega_eval.log`, `logs/ngpu_lm8_mega_highalpha.log`, ALL `drift=0`):**

| LM | `alpha` | `FLEURS` | `INDICVOICES` (`strict`) | `KATHBATH` | Macro CER (`strict`) | Matra / Space | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bpe8_clean` (prev best) | `0.10` | `3.02%` | `3.78%` (`3.79%`) | `2.96%` | `3.257%` (`3.260%`) | `262 / 69` | `0.0046` |
| `bpe8_mega` | `0.05` | `3.06%` | `3.79%` (`3.80%`) | `3.01%` | `3.283%` (`3.287%`) | `260 / 71` | `0.0057` |
| `bpe8_mega` | `0.10` | `3.02%` | `3.79%` (`3.80%`) | `2.93%` | `3.245%` (`3.249%`) | `265 / 71` | `0.0055` |
| `bpe8_mega` | `0.15` | `2.98%` | `3.82%` (`3.83%`) | `2.88%` | `3.226%` (`3.230%`) | `263 / 73` | `0.0056` |
| `bpe8_mega` | `0.20` | `3.00%` | `3.83%` (`3.84%`) | `2.87%` | `3.232%` (`3.236%`) | `265 / 71` | `0.0055` |
| `bpe8_mega` | `0.25` | `2.97%` | `3.85%` (`3.87%`) | `2.88%` | `3.234%` (`3.238%`) | `265 / 77` | `0.0046` |
| **`bpe8_mega`** | **`0.30`** | **`2.93%`** | **`3.86%` (`3.87%`)** | **`2.85%`** | **`3.215%` (`3.219%`)** | **`258 / 76`** | **`0.0045`** |
| `bpe8_mega` | `0.35` | `2.96%` | `3.90%` (`3.91%`) | `2.81%` | `3.222%` (`3.226%`) | `260 / 80` | `0.0049` |
| `bpe8_mega` | `0.40` | `3.04%` | `3.97%` (`3.98%`) | `2.83%` | `3.279%` (`3.283%`) | `255 / 81` | `0.0045` |
| `bpe8_mega` | `0.50` | `3.09%` | `4.05%` (`4.07%`) | `2.81%` | `3.318%` (`3.322%`) | `253 / 80` | `0.0045` |

- New internal dev best: **`3.215%` (`-0.042 pp` vs `bpe8_clean`, `-0.548 pp` vs Run 0, `0` drift, `RTF=0.0045`)**. *(Stays local on RazerM for Run 5 post-eval — no need to upload to Vast.ai!)*

### Private HF Dataset Staging (`Critic 3: PASS`)
- **Repo:** `virajsh4h/gujarati-asr-run5-stage` (`private=True` verified pre-upload AND post-upload)
- **Bundle:** **`18/18` files matched exact remote byte sizes** (`29,954,685,571 B` / **`29.95 GB / 27.90 GiB`**):
  - `6` uncompressed PAX `.tar` shards (`24.49 GB / 22.81 GiB` wrapping `24.13 GB` raw `.flac`, `199,000` unique clips = `375.68h` train + `2.76h` dev, `0` missing, `0` duplicates, `0` `shrutilipi`, `649` unreferenced dirty clips skipped).
  - `6` portable `__DATA_ROOT__/audio/...` manifests (`0` fw hits, `0` speaker overlap) + `eval_firewall.json` + `SHA256SUMS.txt` (`16` entries) + refreshed `README.md` (`3,762 B`, `hf download --exclude "outputs/**"`, notes LM stays local).
  - `3` `.nemo` checkpoints (`run3_best.nemo`, `ep0_half.nemo`, `SraVaani-nemo-checkpoint.nemo`).
- **Guide:** `docs/vast_launch_guide.txt` (`scripts/run_vast.sh`).
