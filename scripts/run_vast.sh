#!/usr/bin/env bash
# End-to-end Run 5 (full17, 25s, differential LR) trainer launcher for Vast.ai.
# Designed for 32 GB RTX 5090 (auto-falls back to bs=4, grad_accum=8 if VRAM gate fails).
set -euo pipefail

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_REPO="${HF_REPO:-virajsh4h/gujarati-asr-run5-stage}"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
DATA_DIR="${DATA_DIR:-/workspace/guj_data}"
MAX_EPOCHS="${MAX_EPOCHS:-3}"
RUN_NAME="${RUN_NAME:-run5_full17_25s}"
LOW_LR_MULT="${LOW_LR_MULT:-0.25}"
LR="${LR:-1.5e-5}"
FLEURS_MULT="${FLEURS_MULT:-1}"
KATHBATH_MULT="${KATHBATH_MULT:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
MAX_PEAK_GB="${MAX_PEAK_GB:-}"
NUM_WORKERS="${NUM_WORKERS:-8}"
FUSED_BATCH_SIZE="${FUSED_BATCH_SIZE:-1}"
MIN_FREE_GB="${MIN_FREE_GB:-95}"
OPTIMIZER="${OPTIMIZER:-adamw_8bit}"
EVERY_N_TRAIN_STEPS="${EVERY_N_TRAIN_STEPS:-0}"
PULL_LM="${PULL_LM:-1}"
SKIP_CHECKSUMS="${SKIP_CHECKSUMS:-0}"
RESUME_CKPT="${RESUME_CKPT:-}"

OUT_DIR="${REPO_ROOT}/runs/${RUN_NAME}"
LOG_DIR="${REPO_ROOT}/logs"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"
STAGE_DIR="${DATA_DIR}/hf_stage"
EXTRACT_ROOT="${DATA_DIR}/extracted"
EXTRACTED_MARKER="${EXTRACT_ROOT}/.extracted_ok"

mkdir -p "${OUT_DIR}" "${LOG_DIR}" "${STAGE_DIR}" "${EXTRACT_ROOT}" "${TRITON_CACHE_DIR}" "${MPLCONFIGDIR}"

banner() {
  echo ""
  echo "================================================================================"
  echo "---- $1 ----"
  echo "================================================================================"
}

# Resolve python binary (prefer repo venv if present, else system python3).
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# ---- STAGE 1: HARDWARE, DISK, SHM, RAM, COMPILER & TMUX CHECK ----
banner "STAGE 1: HARDWARE, DISK, /dev/shm & TMUX CHECK"
echo "HF_REPO=${HF_REPO}"
echo "REPO_ROOT=${REPO_ROOT}"
echo "DATA_DIR=${DATA_DIR}"
echo "OUT_DIR=${OUT_DIR}"
echo "RUN_NAME=${RUN_NAME} | epochs=${MAX_EPOCHS} | lr=${LR} | low_lr_mult=${LOW_LR_MULT}"
echo "FLEURS_MULT=${FLEURS_MULT} | KATHBATH_MULT=${KATHBATH_MULT} | optimizer=${OPTIMIZER}"
echo "EVERY_N_TRAIN_STEPS=${EVERY_N_TRAIN_STEPS} | NUM_WORKERS=${NUM_WORKERS}"
echo "PYTHON_BIN=${PYTHON_BIN} ($("${PYTHON_BIN}" --version 2>&1))"
echo "TRITON_CACHE_DIR=${TRITON_CACHE_DIR} | MPLCONFIGDIR=${MPLCONFIGDIR}"

if [[ -z "${TMUX:-}" ]]; then
  echo "WARNING: Not running inside a tmux session! An SSH drop will kill training."
  echo "         Strongly recommended: tmux new -s run5"
else
  echo "tmux session detected: TMUX=${TMUX}"
fi

# Check build tools for native wheels (e.g. texterrors / sentencepiece fallback builds).
if ! command -v gcc >/dev/null 2>&1 || ! command -v python3-config >/dev/null 2>&1; then
  echo "WARNING: gcc and/or python3-config not found on PATH."
  echo "         If native wheels (e.g. texterrors) fail to build, run:"
  echo "           apt-get update && apt-get install -y build-essential python3-dev"
else
  echo "Compiler check: gcc=$(command -v gcc), python3-config=$(command -v python3-config)"
fi

nvidia-smi
CUDA_VERSION="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
echo "Detected driver CUDA Version: ${CUDA_VERSION:-unknown}"

echo "---- Disk usage ----"
df -h "${DATA_DIR}" "${OUT_DIR}"
for check_dir in "${DATA_DIR}" "${OUT_DIR}"; do
  FREE_KB="$(df -Pk "${check_dir}" | awk 'NR==2 {print $4}')"
  FREE_GB="$((FREE_KB / 1024 / 1024))"
  echo "Free disk at ${check_dir}: ${FREE_GB} GB (minimum required: ${MIN_FREE_GB} GB)"
  if (( FREE_GB < MIN_FREE_GB )); then
    echo "ERROR: Insufficient free disk at ${check_dir} (${FREE_GB} GB < ${MIN_FREE_GB} GB). Resize volume before proceeding." >&2
    exit 1
  fi
done

echo "---- /dev/shm check ----"
df -h /dev/shm
SHM_FREE_KB="$(df -Pk /dev/shm | awk 'NR==2 {print $4}')"
SHM_FREE_GB="$((SHM_FREE_KB / 1024 / 1024))"
if (( SHM_FREE_GB < 4 )); then
  echo "WARNING: /dev/shm has only ${SHM_FREE_GB} GB free (< 4 GB)! With num_workers=${NUM_WORKERS}, pin_memory=True"
  echo "         DataLoader workers may crash with 'Bus error' / shared memory exhaustion."
  echo "         Set --shm-size=16g on container launch or lower NUM_WORKERS."
else
  echo "/dev/shm free: ${SHM_FREE_GB} GB (OK)"
fi

echo "---- System memory ----"
free -h

# ---- STAGE 2: SAFE ENVIRONMENT, KERNEL & HF AUTH CHECK ----
banner "STAGE 2: SAFE ENVIRONMENT & LIVE CUDA/NUMBA VERIFICATION"
HAS_CUDA_TORCH=0
if "${PYTHON_BIN}" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  HAS_CUDA_TORCH=1
  TORCH_INFO="$("${PYTHON_BIN}" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())")"
  echo "Existing CUDA torch detected: ${TORCH_INFO}"
else
  echo "No working CUDA torch detected yet."
fi

install_missing_deps_preserving_torch() {
  local req_file="$1"
  local constraint_file filtered_req
  constraint_file="$(mktemp /tmp/torch_constraint.XXXXXX)"
  filtered_req="$(mktemp /tmp/reqs_no_torch.XXXXXX)"
  "${PYTHON_BIN}" - <<'PYPIN' > "${constraint_file}"
for pkg in ("torch", "torchvision", "torchaudio"):
    try:
        mod = __import__(pkg)
        print(f"{pkg}=={mod.__version__}")
    except Exception:
        pass
PYPIN
  echo "Preserving pre-installed PyTorch stack via constraints:"
  cat "${constraint_file}"
  grep -Ev '^(torch|torchvision|torchaudio|triton)([=<>!~]|$)|^(nvidia-|cuda-)' "${req_file}" > "${filtered_req}"
  "${PYTHON_BIN}" -m pip install -c "${constraint_file}" -r "${filtered_req}"
  rm -f "${constraint_file}" "${filtered_req}"
}

NEED_DEPS=0
if ! "${PYTHON_BIN}" -c "import nemo.collections.asr, bitsandbytes, triton, numba, soundfile, sentencepiece, huggingface_hub" >/dev/null 2>&1; then
  NEED_DEPS=1
fi

if (( NEED_DEPS == 1 )); then
  REQ_FILE="${REPO_ROOT}/requirements-wsl-cu13.txt"
  if [[ ! -f "${REQ_FILE}" ]]; then
    echo "ERROR: Required packages missing and ${REQ_FILE} not found." >&2
    exit 1
  fi

  if (( HAS_CUDA_TORCH == 1 )); then
    # Works safely on BOTH CUDA 12.x and CUDA 13.x templates without clobbering torch/cuda/triton.
    echo "Installing non-torch/non-cuda deps while preserving template PyTorch/CUDA stack..."
    install_missing_deps_preserving_torch "${REQ_FILE}"
  else
    CUDA_MAJOR=0
    CUDA_MINOR=0
    if [[ -n "${CUDA_VERSION}" ]]; then
      CUDA_MAJOR="${CUDA_VERSION%%.*}"
      CUDA_MINOR="${CUDA_VERSION#*.}"
    fi
    if (( 10#${CUDA_MAJOR} > 13 || (10#${CUDA_MAJOR} == 13 && 10#${CUDA_MINOR} >= 2) )); then
      echo "CUDA ${CUDA_VERSION} (>= 13.2) detected with no working CUDA torch; installing pinned cu132 stack..."
      "${PYTHON_BIN}" -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r "${REQ_FILE}"
    else
      echo "ERROR: No working CUDA torch and driver CUDA ${CUDA_VERSION:-unknown} < 13.2." >&2
      echo "       Refusing to install cu132 torch wheels over a CUDA < 13.2 template." >&2
      exit 1
    fi
  fi
fi

# Verify torch, NeMo, Numba @cuda.jit, bf16 matmul, 8-bit AdamW8bit uint8 state, triton, soundfile, AND HF auth.
"${PYTHON_BIN}" - <<'PYCHECK'
import os
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
import numpy as np
import soundfile
import sentencepiece
import triton
import bitsandbytes
import torch
from numba import cuda
import nemo
import nemo.collections.asr as nemo_asr
from huggingface_hub import HfApi

print("---- ENV SMOKE CHECK ----")
print(f"torch         : {torch.__version__} (cuda={torch.version.cuda}, avail={torch.cuda.is_available()})")
print(f"gpu           : {torch.cuda.get_device_name(0)}")
print(f"nemo          : {nemo.__version__}")
print(f"triton        : {triton.__version__}")
print(f"bitsandbytes  : {bitsandbytes.__version__}")
print(f"soundfile     : {soundfile.__version__}")
print(f"sentencepiece : {sentencepiece.__version__}")

assert torch.cuda.is_available(), "CUDA not available!"
# bf16 matmul check
a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
assert torch.isfinite(c).all(), "bf16 matmul produced non-finite values!"
print("bf16 matmul   : OK")

# Real Numba @cuda.jit kernel launch check (critical for NeMo TDT loss!)
@cuda.jit
def add_one(arr):
    idx = cuda.grid(1)
    if idx < arr.size:
        arr[idx] += 1.0

buf = np.zeros(32, dtype=np.float32)
d_buf = cuda.to_device(buf)
add_one[1, 32](d_buf)
cuda.synchronize()
out = d_buf.copy_to_host()
assert np.allclose(out, 1.0), f"Numba CUDA kernel failed: {out[:5]}"
print("numba @cuda.jit: OK")

# Verify AdamW8bit genuinely uses 8-bit quantized uint8 state (tensor size > min_8bit_size=4096).
p = torch.nn.Parameter(torch.randn(8192, device="cuda"))
opt = bitsandbytes.optim.AdamW8bit([{"params": [p], "lr": 1e-4}])
(p.pow(2).sum()).backward()
opt.step()
state1_dtype = opt.state[p]["state1"].dtype
assert state1_dtype == torch.uint8, f"Expected uint8 8-bit state, got {state1_dtype}"
print(f"AdamW8bit step: OK (state1.dtype={state1_dtype})")

# Verify HF authentication before downloading private dataset repo.
who = HfApi().whoami()
print(f"HF auth       : OK (user={who.get('name', 'unknown')})")
PYCHECK

# Enable hf_transfer only if installed.
if "${PYTHON_BIN}" -c "import hf_transfer" >/dev/null 2>&1; then
  export HF_HUB_ENABLE_HF_TRANSFER=1
  echo "HF_HUB_ENABLE_HF_TRANSFER=1 (hf_transfer installed)"
else
  export HF_HUB_ENABLE_HF_TRANSFER=0
  echo "HF_HUB_ENABLE_HF_TRANSFER=0 (hf_transfer not installed; using standard HTTP download)"
fi

if command -v hf >/dev/null 2>&1; then
  HF_CLI=(hf)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_CLI=(huggingface-cli)
else
  echo "ERROR: Neither 'hf' nor 'huggingface-cli' found on PATH." >&2
  exit 1
fi
echo "Using HF CLI: ${HF_CLI[*]}"

# ---- STAGE 3: DOWNLOAD, VERIFY SHA-256, UNTAR & REWRITE MANIFESTS ----
banner "STAGE 3: DOWNLOAD STAGED DATASET & MODELS FROM ${HF_REPO}"
HF_EXCLUDE=()
if [[ "${PULL_LM}" != "1" ]]; then
  HF_EXCLUDE+=(--exclude "*.arpa")
fi
"${HF_CLI[@]}" download "${HF_REPO}" \
  --repo-type dataset \
  --local-dir "${STAGE_DIR}" \
  --exclude "outputs/**" \
  "${HF_EXCLUDE[@]}"

# Verify SHA-256 checksums (SHA256SUMS.txt first — exact format written by stage_hf_dataset.py).
SHA_FILE=""
for candidate in \
  "${STAGE_DIR}/SHA256SUMS.txt" \
  "${STAGE_DIR}/SHA256SUMS" \
  "${STAGE_DIR}/sha256sums.txt" \
  "${STAGE_DIR}/checksums.sha256"; do
  if [[ -f "${candidate}" ]]; then
    SHA_FILE="${candidate}"
    break
  fi
done
if [[ -n "${SHA_FILE}" ]]; then
  echo "Verifying SHA-256 checksums from ${SHA_FILE}..."
  (cd "${STAGE_DIR}" && sha256sum -c "$(basename "${SHA_FILE}")")
  echo "SHA-256 verification: OK"
elif [[ -f "${STAGE_DIR}/sha256sums.json" ]]; then
  echo "Verifying SHA-256 checksums from ${STAGE_DIR}/sha256sums.json..."
  "${PYTHON_BIN}" - "${STAGE_DIR}" "${STAGE_DIR}/sha256sums.json" <<'PYSHA'
import hashlib, json, sys
from pathlib import Path

stage_dir = Path(sys.argv[1])
meta = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
items = meta.get("files", meta) if isinstance(meta, dict) else meta
checked = 0
for rel, expected in items.items():
    if isinstance(expected, dict):
        expected = expected.get("sha256")
    if not expected:
        continue
    target = stage_dir / rel
    if not target.exists():
        print(f"SKIP missing optional file: {rel}")
        continue
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    assert actual == expected, f"SHA-256 mismatch for {rel}: got {actual}, expected {expected}"
    checked += 1
print(f"SHA-256 verified {checked} files: OK")
PYSHA
elif [[ "${SKIP_CHECKSUMS}" == "1" ]]; then
  echo "WARNING: No checksum file found, continuing because SKIP_CHECKSUMS=1."
else
  echo "ERROR: No SHA-256 checksum file found in ${STAGE_DIR} (set SKIP_CHECKSUMS=1 to override)." >&2
  exit 1
fi

echo "---- Extracting uncompressed .tar shards into ${EXTRACT_ROOT} ----"
if [[ -f "${EXTRACTED_MARKER}" ]]; then
  echo "Found ${EXTRACTED_MARKER}; skipping re-extraction (safe for resume)."
else
  SHARD_COUNT=0
  while IFS= read -r -d '' shard_path; do
    echo "Extracting $(basename "${shard_path}")..."
    tar -xf "${shard_path}" -C "${EXTRACT_ROOT}"
    SHARD_COUNT=$((SHARD_COUNT + 1))
  done < <(find "${STAGE_DIR}" -maxdepth 3 -type f -name "*.tar" -print0 | sort -z)
  if (( SHARD_COUNT == 0 )); then
    echo "ERROR: No .tar shards found under ${STAGE_DIR}! Download may be incomplete." >&2
    exit 1
  fi
  echo "Extracted ${SHARD_COUNT} tar shard(s)."
  date -u +"%Y-%m-%dT%H:%M:%SZ shards=${SHARD_COUNT}" > "${EXTRACTED_MARKER}"
fi

# Locate manifests directory.
MANIFEST_SRC_DIR=""
for cand in "${STAGE_DIR}/manifests" "${EXTRACT_ROOT}/data/full_manifest/manifests" "${EXTRACT_ROOT}/manifests"; do
  if [[ -f "${cand}/train_indicvoices_clean.jsonl" ]]; then
    MANIFEST_SRC_DIR="${cand}"
    break
  fi
done
if [[ -z "${MANIFEST_SRC_DIR}" ]]; then
  echo "ERROR: Could not locate train_indicvoices_clean.jsonl in ${STAGE_DIR} or ${EXTRACT_ROOT}." >&2
  exit 1
fi

RUNTIME_MANIFEST_DIR="${DATA_DIR}/manifests_resolved"
mkdir -p "${RUNTIME_MANIFEST_DIR}"
echo "Rewriting __DATA_ROOT__ (and fallback __REPO_ROOT__) placeholders from ${MANIFEST_SRC_DIR} -> ${RUNTIME_MANIFEST_DIR}..."
"${PYTHON_BIN}" - "${MANIFEST_SRC_DIR}" "${RUNTIME_MANIFEST_DIR}" "${EXTRACT_ROOT}" <<'PYMANIFEST'
import json, sys
from pathlib import Path

src_dir = Path(sys.argv[1])
dst_dir = Path(sys.argv[2])
extract_root = Path(sys.argv[3]).resolve()
replacement_root = str(extract_root)

forbidden_tokens = ("__DATA_ROOT__", "__REPO_ROOT__", "/home/meghm")
names = [
    "train_fleurs_clean.jsonl",
    "train_kathbath_clean.jsonl",
    "train_indicvoices_clean.jsonl",
    "dev_fleurs.jsonl",
    "dev_indicvoices.jsonl",
    "dev_kathbath.jsonl",
]

for name in names:
    src = src_dir / name
    assert src.exists(), f"Missing manifest: {src}"
    dst = dst_dir / name
    rows = []
    with src.open(encoding="utf-8") as handle:
        for line_num, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            fp = row["audio_filepath"]
            if "__DATA_ROOT__" in fp:
                fp = fp.replace("__DATA_ROOT__", replacement_root)
            elif "__REPO_ROOT__" in fp:
                rel_part = fp.split("__REPO_ROOT__", 1)[1].lstrip("/")
                if (extract_root / rel_part).exists():
                    fp = str(extract_root / rel_part)
                elif rel_part.startswith("data/full_manifest/") and (extract_root / rel_part.removeprefix("data/full_manifest/")).exists():
                    fp = str(extract_root / rel_part.removeprefix("data/full_manifest/"))
                else:
                    fp = fp.replace("__REPO_ROOT__", replacement_root)
            row["audio_filepath"] = fp
            for tok in forbidden_tokens:
                assert tok not in fp, f"Forbidden token {tok!r} remains in {name}:{line_num}: {fp}"
            rows.append(row)

    with dst.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Verify first 5 rows AND ~50 evenly spaced rows across the entire manifest actually exist.
    check_indices = set(range(min(5, len(rows))))
    if len(rows) > 5:
        stride = max(1, len(rows) // 50)
        check_indices.update(range(0, len(rows), stride))
        check_indices.add(len(rows) - 1)
    for idx in sorted(check_indices):
        audio_path = Path(rows[idx]["audio_filepath"])
        assert audio_path.is_file(), (
            f"Resolved audio path missing in {name} row {idx + 1}: {audio_path}"
        )
    print(f"OK {name}: {len(rows)} rows (all rows clean; {len(check_indices)} files verified on disk)")
PYMANIFEST

# Resolve starting checkpoint (stage_hf_dataset.py stages checkpoints/run3_best.nemo).
START_CKPT=""
for cand in \
  "${STAGE_DIR}/checkpoints/run3_best.nemo" \
  "${STAGE_DIR}/models/run3_clean_top8/best.nemo" \
  "${STAGE_DIR}/run3_clean_top8/best.nemo" \
  "${STAGE_DIR}/best.nemo" \
  "${REPO_ROOT}/runs/run3_clean_top8/best.nemo"; do
  if [[ -f "${cand}" ]]; then
    START_CKPT="${cand}"
    break
  fi
done
if [[ -z "${START_CKPT}" ]]; then
  echo "ERROR: Could not locate starting run3_best.nemo checkpoint." >&2
  exit 1
fi
echo "Starting checkpoint: ${START_CKPT}"

# Resolve max_tu_report.json if staged or present in repo.
MAX_TU_JSON=""
for cand in \
  "${STAGE_DIR}/max_tu_report.json" \
  "${REPO_ROOT}/runs/run5_prep/max_tu_report.json"; do
  if [[ -f "${cand}" ]]; then
    MAX_TU_JSON="${cand}"
    break
  fi
done
MAX_U="$("${PYTHON_BIN}" - "${MAX_TU_JSON}" <<'PYMAXU'
import json, sys
from pathlib import Path
path_str = sys.argv[1]
if path_str and Path(path_str).exists():
    data = json.loads(Path(path_str).read_text(encoding="utf-8"))
    val = data.get("duration_caps", {}).get("le_25.0s", {}).get("ALL_COMBINED", {}).get("max_U")
    if val:
        print(int(val))
        raise SystemExit(0)
print(254)
PYMAXU
)"
echo "Using worst-case max_U=${MAX_U} (from ${MAX_TU_JSON:-default fallback})"

# Auto-derive peak_reserved VRAM limit (GPU total GiB - 3.5 GiB headroom) if not overridden.
if [[ -z "${MAX_PEAK_GB}" ]]; then
  MAX_PEAK_GB="$("${PYTHON_BIN}" -c "import torch; total=torch.cuda.get_device_properties(0).total_memory/(1024**3); print(f'{max(4.0, total - 3.5):.2f}')")"
fi

# ---- STAGE 4: SYNTHETIC WORST-CASE VRAM GATE ----
banner "STAGE 4: VRAM GATE (full17, 25.0s, max_U=${MAX_U}, peak_reserved <= ${MAX_PEAK_GB} GiB)"
if "${PYTHON_BIN}" "${REPO_ROOT}/scripts/vram_gate.py" \
  --checkpoint "${START_CKPT}" \
  --mode full17 \
  --batch-size "${BATCH_SIZE}" \
  --max-duration 25.0 \
  --max-u "${MAX_U}" \
  --fused-batch-size "${FUSED_BATCH_SIZE}" \
  --optimizer "${OPTIMIZER}" \
  --max-peak-gb "${MAX_PEAK_GB}"; then
  echo "VRAM gate PASSED at batch_size=${BATCH_SIZE}, grad_accum=${GRAD_ACCUM}"
elif (( BATCH_SIZE > 4 )); then
  echo "WARNING: VRAM gate failed at batch_size=${BATCH_SIZE}. Auto-falling back to batch_size=4, grad_accum=8..."
  BATCH_SIZE=4
  GRAD_ACCUM=8
  if "${PYTHON_BIN}" "${REPO_ROOT}/scripts/vram_gate.py" \
    --checkpoint "${START_CKPT}" \
    --mode full17 \
    --batch-size "${BATCH_SIZE}" \
    --max-duration 25.0 \
    --max-u "${MAX_U}" \
    --fused-batch-size "${FUSED_BATCH_SIZE}" \
    --optimizer "${OPTIMIZER}" \
    --max-peak-gb "${MAX_PEAK_GB}"; then
    echo "VRAM gate PASSED at fallback batch_size=${BATCH_SIZE}, grad_accum=${GRAD_ACCUM}"
  else
    echo "ERROR: VRAM gate FAILED even at fallback batch_size=4. Aborting before training!" >&2
    exit 2
  fi
else
  echo "ERROR: VRAM gate FAILED at batch_size=${BATCH_SIZE} (already <= 4). Aborting before training!" >&2
  exit 2
fi

# ---- STAGE 5: FULL-17 TRAINING ----
banner "STAGE 5: LAUNCHING ${RUN_NAME} (full17, 25.0s, bs=${BATCH_SIZE}x${GRAD_ACCUM})"
TRAIN_MANIFESTS=()
for ((i = 0; i < FLEURS_MULT; i++)); do
  TRAIN_MANIFESTS+=("${RUNTIME_MANIFEST_DIR}/train_fleurs_clean.jsonl")
done
for ((i = 0; i < KATHBATH_MULT; i++)); do
  TRAIN_MANIFESTS+=("${RUNTIME_MANIFEST_DIR}/train_kathbath_clean.jsonl")
done
TRAIN_MANIFESTS+=("${RUNTIME_MANIFEST_DIR}/train_indicvoices_clean.jsonl")

DEV_MANIFESTS=(
  "${RUNTIME_MANIFEST_DIR}/dev_fleurs.jsonl"
  "${RUNTIME_MANIFEST_DIR}/dev_indicvoices.jsonl"
  "${RUNTIME_MANIFEST_DIR}/dev_kathbath.jsonl"
)

TRAIN_CMD=(
  "${PYTHON_BIN}" -u -m guj_asr.train_sravaani
  --checkpoint "${START_CKPT}"
  --train-manifest "${TRAIN_MANIFESTS[@]}"
  --dev-manifest "${DEV_MANIFESTS[@]}"
  --out-dir "${OUT_DIR}"
  --mode full17
  --low-lr-mult "${LOW_LR_MULT}"
  --lr "${LR}"
  --optimizer "${OPTIMIZER}"
  --max-duration 25.0
  --epochs "${MAX_EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --fused-batch-size "${FUSED_BATCH_SIZE}"
  --val-check-interval 0.5
  --save-top-k -1
  --every-n-train-steps "${EVERY_N_TRAIN_STEPS}"
  --empty-cache-every 0
  --num-workers "${NUM_WORKERS}"
)
if [[ -n "${RESUME_CKPT}" ]]; then
  echo "NOTE: RESUME_CKPT is set — train_sravaani.py will NOT auto-promote ckpt_cb.best_model_path;"
  echo "      it will only export best_full_val.nemo from verified full-validation checkpoints in this session."
  TRAIN_CMD+=(--resume-ckpt "${RESUME_CKPT}")
fi

echo "Command: ${TRAIN_CMD[*]}"
"${TRAIN_CMD[@]}" 2>&1 | tee "${LOG_FILE}"

# ---- STAGE 6: PER-FILE VERIFIED UPLOAD TO PRIVATE HF REPO (NO /tmp COPY!) ----
banner "STAGE 6: UPLOADING OUTPUTS DIRECTLY FROM ${OUT_DIR} TO ${HF_REPO}/outputs/${RUN_NAME}/"
mkdir -p "${OUT_DIR}/logs"
if [[ -f "${LOG_FILE}" ]]; then
  cp -f "${LOG_FILE}" "${OUT_DIR}/logs/"
fi

"${PYTHON_BIN}" - "${HF_REPO}" "${OUT_DIR}" "outputs/${RUN_NAME}" <<'PYUPLOAD'
import sys
import time
from pathlib import Path
from huggingface_hub import HfApi

repo_id = sys.argv[1]
out_dir = Path(sys.argv[2]).resolve()
remote_prefix = sys.argv[3].strip("/")

api = HfApi()
info = api.dataset_info(repo_id=repo_id, files_metadata=True)
if not getattr(info, "private", False):
    raise RuntimeError(
        f"REFUSING to upload checkpoints to non-private HF repo {repo_id}! "
        f"Set repository visibility to private first."
    )

remote_sizes = {}
for sibling in info.siblings or []:
    size = getattr(sibling, "size", None)
    if size is not None:
        remote_sizes[sibling.rfilename] = int(size)

local_files = sorted(p for p in out_dir.rglob("*") if p.is_file())
assert local_files, f"No output files found under {out_dir}"
print(f"Found {len(local_files)} file(s) to upload to private dataset repo {repo_id}/{remote_prefix}/")

uploaded = []
for local_path in local_files:
    rel_path = local_path.relative_to(out_dir).as_posix()
    remote_path = f"{remote_prefix}/{rel_path}"
    local_size = local_path.stat().st_size

    # Never skip mutable files by byte size alone (resumed last.ckpt keeps same tensor shapes).
    is_mutable = (
        rel_path in ("last.ckpt", "best.nemo", "best_full_val.nemo")
        or rel_path.startswith(("logs/", "lightning_logs/"))
    )
    if not is_mutable and remote_sizes.get(remote_path) == local_size:
        print(f"  [SKIP exact match] {remote_path} ({local_size:,} B)", flush=True)
        uploaded.append((remote_path, local_size))
        continue

    last_err = None
    for attempt in range(1, 5):
        try:
            print(
                f"  [UPLOAD {attempt}/4] {remote_path} ({local_size:,} B)...",
                flush=True,
            )
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Upload {remote_path}",
            )
            # Re-check exact byte size on remote.
            refreshed = api.dataset_info(repo_id=repo_id, files_metadata=True)
            remote_map = {
                s.rfilename: int(s.size)
                for s in (refreshed.siblings or [])
                if getattr(s, "size", None) is not None
            }
            remote_size = remote_map.get(remote_path)
            if remote_size != local_size:
                raise RuntimeError(
                    f"Size mismatch for {remote_path}: remote={remote_size} vs local={local_size}"
                )
            print(f"  [VERIFIED] {remote_path} ({local_size:,} B)", flush=True)
            uploaded.append((remote_path, local_size))
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            wait_s = min(60, 5 * (2 ** (attempt - 1)))
            print(f"  [RETRY in {wait_s}s] {remote_path}: {exc}", flush=True)
            time.sleep(wait_s)
    if last_err is not None:
        raise RuntimeError(f"Failed to upload {remote_path} after 4 attempts: {last_err}")

print("\n---- VERIFIED REMOTE FILES ----")
for remote_path, size in uploaded:
    print(f"  - {remote_path} ({size:,} B)")
PYUPLOAD

banner "UPLOAD COMPLETE — VERIFY IN HF WEB UI & DESTROY INSTANCE"
echo "Verify these files exist at: https://huggingface.co/datasets/${HF_REPO}/tree/main/outputs/${RUN_NAME}"
echo "  (Note: if RESUME_CKPT was used, look for best_full_val.nemo rather than best.nemo.)"
echo ""
echo "################################################################################"
echo "#  BIG WARNING: DESTROY the Vast.ai instance NOW once you confirm the upload!  #"
echo "#  Do NOT just Stop — STOPPED instances KEEP BILLING for disk storage!         #"
echo "################################################################################"
