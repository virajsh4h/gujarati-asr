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
| Run 3 (ready) | `top8` from **`ep0_half.nemo`**, `AdamW8bit`, **`lr=1.5e-5`**, `BatchNorm` locked `.eval()`, `bs=2x16`, `fbs=1`, `max_dur=12.0`, 1 ep | Clean Gujarati-only (`train_*_clean.jsonl`): `3x` FLEURS (`5,343`, 2.6%) / `2x` Kathbath (`65,118`, 31.8%) / `1x` IndicVoices (`134,215`, 65.6%) = `204,676` clips | TBD | TBD | TBD | TBD | Dropped `83` non-Guj rows from FLEURS & `566` (`unintelligible`) from IndicVoices. Next after Run 3: **NeMo NGPU-LM** shallow fusion! |
