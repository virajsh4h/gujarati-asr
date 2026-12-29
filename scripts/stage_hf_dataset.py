#!/usr/bin/env python3
"""Stage and optionally upload the clean Run 5 Gujarati ASR dataset for Vast.ai.

Stages only the audio files referenced by the 6 clean train/dev manifests
(excluding shrutilipi and any unreferenced clips), packs them into uncompressed
~4.8 GB .tar shards, rewrites manifest paths to __DATA_ROOT__/audio/...,
hardlinks the 3 needed .nemo checkpoints, verifies 100% tar-index coverage,
writes SHA256SUMS.txt and README.md, and optionally uploads everything to a
private Hugging Face dataset repository with strict privacy and byte-size checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_BASE_DIR = PROJECT_ROOT / "data" / "full_manifest" / "audio"
MANIFEST_SOURCE_DIR = PROJECT_ROOT / "data" / "full_manifest" / "manifests"
FIREWALL_SOURCE_PATH = PROJECT_ROOT / "data" / "eval_firewall.json"
DEFAULT_STAGE_DIR = PROJECT_ROOT / "data" / "vast_stage"
DEFAULT_REPO_ID = "virajsh4h/gujarati-asr-run5-stage"
DATA_ROOT_TOKEN = "__DATA_ROOT__"
DURATION_CAP_SECONDS = 25.0
TARGET_SHARD_BYTES = 4_800_000_000  # 4.8 GB (~4.47 GiB) per uncompressed shard
HASH_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB streaming buffer
PROGRESS_INTERVAL = 25_000

CLEAN_SOURCES = ("fleurs", "fleurs_val", "kathbath", "indicvoices")

MANIFEST_NAMES = (
    "train_fleurs_clean.jsonl",
    "train_kathbath_clean.jsonl",
    "train_indicvoices_clean.jsonl",
    "dev_fleurs.jsonl",
    "dev_indicvoices.jsonl",
    "dev_kathbath.jsonl",
)

CHECKPOINT_SOURCES: Dict[str, Path] = {
    "run3_best.nemo": PROJECT_ROOT / "runs" / "run3_clean_top8" / "best.nemo",
    "ep0_half.nemo": PROJECT_ROOT / "runs" / "run1_frozen" / "ep0_half.nemo",
    "SraVaani-nemo-checkpoint.nemo": (
        PROJECT_ROOT / "checkpoints" / "SraVaani-nemo-checkpoint.nemo"
    ),
}


def print_section(title: str) -> None:
    line = "-" * 72
    print(f"\n{line}\n{title}\n{line}", flush=True)


def format_bytes(num_bytes: int) -> str:
    gib = num_bytes / (1024**3)
    gb = num_bytes / (1000**3)
    return f"{num_bytes:,} B ({gb:.2f} GB / {gib:.2f} GiB)"


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.path.samefile(src, dst):
            return "existing-hardlink"
        if dst.stat().st_size == src.stat().st_size:
            dst.unlink()
        else:
            dst.unlink()
    try:
        os.link(src, dst)
        return "hardlinked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def count_disk_flacs() -> Dict[str, int]:
    disk_counts: Dict[str, int] = {}
    for source_name in CLEAN_SOURCES:
        source_dir = AUDIO_BASE_DIR / source_name
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Expected audio directory missing: {source_dir}")
        disk_counts[source_name] = sum(1 for _ in source_dir.rglob("*.flac"))
    return disk_counts


def inspect_and_rewrite_manifests(
    stage_dir: Path,
) -> Tuple[List[Dict[str, object]], Dict[str, Tuple[Path, int]]]:
    print_section("STEP 1: Verify manifests, audio clips, and write portable manifests")

    audio_prefix = str(AUDIO_BASE_DIR.resolve()) + os.sep
    portable_manifest_dir = stage_dir / "manifests"
    portable_manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest_stats: List[Dict[str, object]] = []
    unique_audio: Dict[str, Tuple[Path, int]] = {}
    train_paths = set()
    dev_paths = set()
    missing_files: List[str] = []
    empty_files: List[str] = []
    referenced_per_source: Dict[str, set] = {name: set() for name in CLEAN_SOURCES}

    for manifest_name in MANIFEST_NAMES:
        src_path = MANIFEST_SOURCE_DIR / manifest_name
        if not src_path.is_file():
            raise FileNotFoundError(f"Required manifest not found: {src_path}")

        dst_path = portable_manifest_dir / manifest_name
        tmp_path = dst_path.with_suffix(".jsonl.tmp")

        clip_count = 0
        total_duration_sec = 0.0
        clips_le_25s = 0
        duration_le_25s_sec = 0.0
        manifest_audio_bytes = 0
        is_train = manifest_name.startswith("train_")
        is_dev = manifest_name.startswith("dev_")

        with src_path.open("r", encoding="utf-8") as src_handle, tmp_path.open(
            "w", encoding="utf-8"
        ) as dst_handle:
            for line_number, raw_line in enumerate(src_handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if "audio_filepath" not in record or "duration" not in record:
                    raise ValueError(
                        f"{manifest_name}:{line_number} missing audio_filepath or duration"
                    )

                audio_path_str = record["audio_filepath"]
                if not audio_path_str.startswith(audio_prefix):
                    raise ValueError(
                        f"{manifest_name}:{line_number} unexpected audio prefix: "
                        f"{audio_path_str}"
                    )

                rel_under_audio = audio_path_str[len(audio_prefix) :]
                source_folder = rel_under_audio.split("/", 1)[0]
                if source_folder not in CLEAN_SOURCES:
                    raise ValueError(
                        f"{manifest_name}:{line_number} references disallowed source "
                        f"'{source_folder}': {audio_path_str}"
                    )

                arcname = f"audio/{rel_under_audio}"
                abs_path = Path(audio_path_str)
                if not abs_path.is_file():
                    missing_files.append(f"{manifest_name}:{line_number} -> {audio_path_str}")
                    continue

                file_size = abs_path.stat().st_size
                if file_size <= 0:
                    empty_files.append(f"{manifest_name}:{line_number} -> {audio_path_str}")
                    continue

                duration = float(record["duration"])
                clip_count += 1
                total_duration_sec += duration
                manifest_audio_bytes += file_size
                if duration <= DURATION_CAP_SECONDS:
                    clips_le_25s += 1
                    duration_le_25s_sec += duration

                if arcname not in unique_audio:
                    unique_audio[arcname] = (abs_path, file_size)
                referenced_per_source[source_folder].add(arcname)
                if is_train:
                    train_paths.add(arcname)
                elif is_dev:
                    dev_paths.add(arcname)

                record["audio_filepath"] = f"{DATA_ROOT_TOKEN}/{arcname}"
                dst_handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        if missing_files or empty_files:
            tmp_path.unlink(missing_ok=True)
            sample_missing = "\n  ".join(missing_files[:20])
            sample_empty = "\n  ".join(empty_files[:20])
            raise FileNotFoundError(
                f"Audio verification failed for {manifest_name}!\n"
                f"Missing count: {len(missing_files)}\n  {sample_missing}\n"
                f"Empty count: {len(empty_files)}\n  {sample_empty}"
            )

        tmp_path.replace(dst_path)
        stats = {
            "manifest": manifest_name,
            "clip_count": clip_count,
            "total_hours": total_duration_sec / 3600.0,
            "total_seconds": total_duration_sec,
            "clips_le_25s": clips_le_25s,
            "hours_le_25s": duration_le_25s_sec / 3600.0,
            "audio_bytes": manifest_audio_bytes,
            "portable_bytes": dst_path.stat().st_size,
        }
        manifest_stats.append(stats)
        print(
            f"  {manifest_name:<30} clips={clip_count:>7,}  "
            f"hours={stats['total_hours']:>7.2f}  "
            f"<=25s={clips_le_25s:>7,} ({stats['hours_le_25s']:>6.2f} h)  "
            f"audio={manifest_audio_bytes / (1000**3):>6.2f} GB",
            flush=True,
        )

    overlap_paths = sorted(train_paths & dev_paths)
    print(f"\n  Train/Dev audio_filepath overlap: {len(overlap_paths)}", flush=True)
    if overlap_paths:
        print(f"  WARNING: sample overlapping paths: {overlap_paths[:5]}", flush=True)

    disk_counts = count_disk_flacs()
    print("\n  Disk vs referenced .flac counts per clean source:", flush=True)
    for source_name in CLEAN_SOURCES:
        on_disk = disk_counts[source_name]
        referenced = len(referenced_per_source[source_name])
        skipped = on_disk - referenced
        print(
            f"    {source_name:<12} on_disk={on_disk:>7,}  "
            f"referenced={referenced:>7,}  skipped={skipped:>5,}",
            flush=True,
        )

    total_unique_bytes = sum(size for _, size in unique_audio.values())
    print(
        f"\n  Total unique audio clips to pack: {len(unique_audio):,}",
        flush=True,
    )
    print(
        f"  Total unique audio payload:       {format_bytes(total_unique_bytes)}",
        flush=True,
    )
    return manifest_stats, unique_audio


def stage_firewall_and_checkpoints(stage_dir: Path) -> List[Path]:
    print_section("STEP 2: Stage eval_firewall.json and .nemo checkpoints")

    staged_files: List[Path] = []
    if not FIREWALL_SOURCE_PATH.is_file():
        raise FileNotFoundError(f"Firewall file missing: {FIREWALL_SOURCE_PATH}")
    firewall_dst = stage_dir / "eval_firewall.json"
    shutil.copy2(FIREWALL_SOURCE_PATH, firewall_dst)
    staged_files.append(firewall_dst)
    print(f"  copied     eval_firewall.json ({format_bytes(firewall_dst.stat().st_size)})", flush=True)

    checkpoints_dir = stage_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    for dst_name, src_path in CHECKPOINT_SOURCES.items():
        if not src_path.is_file():
            raise FileNotFoundError(f"Required checkpoint missing: {src_path}")
        dst_path = checkpoints_dir / dst_name
        method = link_or_copy(src_path, dst_path)
        staged_files.append(dst_path)
        print(
            f"  {method:<10} checkpoints/{dst_name} <- {src_path.relative_to(PROJECT_ROOT)} "
            f"({format_bytes(dst_path.stat().st_size)})",
            flush=True,
        )

    return staged_files


def pack_audio_shards(
    stage_dir: Path,
    unique_audio: Dict[str, Tuple[Path, int]],
    target_shard_bytes: int,
) -> List[Dict[str, object]]:
    print_section(
        f"STEP 3: Pack referenced .flac clips into uncompressed .tar shards "
        f"(target {target_shard_bytes / (1000**3):.2f} GB)"
    )

    shards_dir = stage_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    for stale_path in sorted(shards_dir.glob("audio_shard_*.tar*")):
        stale_path.unlink()

    sorted_items = sorted(unique_audio.items(), key=lambda item: item[0])
    total_items = len(sorted_items)

    shard_infos: List[Dict[str, object]] = []
    shard_index = 0
    current_tar: Optional[tarfile.TarFile] = None
    current_tmp_path: Optional[Path] = None
    current_final_path: Optional[Path] = None
    current_clip_count = 0
    current_payload_bytes = 0
    current_est_bytes = 0
    start_time = time.time()

    def close_current_shard() -> None:
        nonlocal current_tar, current_tmp_path, current_final_path
        nonlocal current_clip_count, current_payload_bytes, current_est_bytes
        if current_tar is None or current_tmp_path is None or current_final_path is None:
            return
        current_tar.close()
        current_tmp_path.replace(current_final_path)
        actual_bytes = current_final_path.stat().st_size
        shard_infos.append(
            {
                "name": current_final_path.name,
                "path": current_final_path,
                "clip_count": current_clip_count,
                "payload_bytes": current_payload_bytes,
                "tar_bytes": actual_bytes,
            }
        )
        print(
            f"  Finalized {current_final_path.name}: clips={current_clip_count:,}  "
            f"tar_size={format_bytes(actual_bytes)}",
            flush=True,
        )
        current_tar = None
        current_tmp_path = None
        current_final_path = None
        current_clip_count = 0
        current_payload_bytes = 0
        current_est_bytes = 0

    for idx, (arcname, (abs_path, file_size)) in enumerate(sorted_items, start=1):
        # Conservative tar record overhead estimate (PAX header + data padding).
        est_entry_bytes = ((file_size + 511) // 512) * 512 + 1536
        if current_tar is not None and current_est_bytes + est_entry_bytes > target_shard_bytes:
            close_current_shard()

        if current_tar is None:
            shard_name = f"audio_shard_{shard_index:03d}.tar"
            shard_index += 1
            current_final_path = shards_dir / shard_name
            current_tmp_path = shards_dir / f".{shard_name}.tmp"
            current_tar = tarfile.open(current_tmp_path, mode="w", format=tarfile.PAX_FORMAT)

        current_tar.add(str(abs_path), arcname=arcname, recursive=False)
        current_clip_count += 1
        current_payload_bytes += file_size
        current_est_bytes += est_entry_bytes

        if idx % PROGRESS_INTERVAL == 0 or idx == total_items:
            elapsed = time.time() - start_time
            print(
                f"  progress: {idx:>7,}/{total_items:,} clips packed "
                f"(shard {shard_index - 1:03d}, elapsed {elapsed:.1f}s)",
                flush=True,
            )

    close_current_shard()
    total_tar_bytes = sum(int(info["tar_bytes"]) for info in shard_infos)
    total_packed_clips = sum(int(info["clip_count"]) for info in shard_infos)
    print(
        f"\n  Packed {total_packed_clips:,} clips into {len(shard_infos)} shards, "
        f"total tar size = {format_bytes(total_tar_bytes)}",
        flush=True,
    )
    return shard_infos


def verify_tar_coverage(
    stage_dir: Path,
    shard_infos: List[Dict[str, object]],
    expected_unique_audio: Dict[str, Tuple[Path, int]],
    manifest_stats: List[Dict[str, object]],
) -> None:
    print_section("STEP 4: Read back tar member indices and verify 100% manifest coverage")

    member_sizes: Dict[str, int] = {}
    duplicate_members: List[str] = []
    non_regular_members: List[str] = []
    size_mismatches: List[str] = []

    for shard_info in shard_infos:
        shard_path = Path(shard_info["path"])
        shard_member_count = 0
        with tarfile.open(shard_path, mode="r") as tf:
            for member in tf:
                if not member.isfile():
                    non_regular_members.append(f"{shard_path.name}:{member.name}")
                    continue
                if member.name in member_sizes:
                    duplicate_members.append(f"{shard_path.name}:{member.name}")
                member_sizes[member.name] = member.size
                shard_member_count += 1
        print(
            f"  Indexed {shard_path.name}: {shard_member_count:,} regular file members",
            flush=True,
        )

    if non_regular_members:
        raise RuntimeError(f"Non-regular members found: {non_regular_members[:10]}")
    if duplicate_members:
        raise RuntimeError(f"Duplicate tar members found: {duplicate_members[:10]}")

    for arcname, (_, expected_size) in expected_unique_audio.items():
        if arcname not in member_sizes:
            raise RuntimeError(f"Unique expected audio missing from tar index: {arcname}")
        if member_sizes[arcname] != expected_size:
            size_mismatches.append(
                f"{arcname}: tar={member_sizes[arcname]} disk={expected_size}"
            )
    if size_mismatches:
        raise RuntimeError(f"Tar member size mismatches: {size_mismatches[:10]}")

    portable_dir = stage_dir / "manifests"
    token_prefix = f"{DATA_ROOT_TOKEN}/"
    for stat in manifest_stats:
        manifest_name = str(stat["manifest"])
        portable_path = portable_dir / manifest_name
        verified_lines = 0
        with portable_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                audio_fp = record["audio_filepath"]
                if not audio_fp.startswith(token_prefix + "audio/"):
                    raise RuntimeError(
                        f"Portable path malformed in {manifest_name}:{line_num}: {audio_fp}"
                    )
                if "/home/meghm" in audio_fp:
                    raise RuntimeError(
                        f"Hardcoded local path leaked into {manifest_name}:{line_num}: {audio_fp}"
                    )
                arcname = audio_fp[len(token_prefix) :]
                if arcname not in member_sizes:
                    raise RuntimeError(
                        f"Missing tar member for {manifest_name}:{line_num}: {arcname}"
                    )
                verified_lines += 1

        if verified_lines != int(stat["clip_count"]):
            raise RuntimeError(
                f"Line count mismatch in {manifest_name}: "
                f"portable={verified_lines} vs source={stat['clip_count']}"
            )
        print(
            f"  PASS {manifest_name:<30} {verified_lines:>7,}/{stat['clip_count']:>7,} "
            f"entries verified in tar index (100.00%)",
            flush=True,
        )

    extra_members = set(member_sizes.keys()) - set(expected_unique_audio.keys())
    if extra_members:
        raise RuntimeError(f"Unexpected extra members in tar shards: {len(extra_members)}")

    print(
        f"\n  TAR INDEX VERIFICATION PASSED: {len(member_sizes):,} unique members, "
        f"0 missing, 0 duplicates, 0 size mismatches, 0 extras.",
        flush=True,
    )


def write_checksums(stage_dir: Path) -> Dict[str, Tuple[str, int]]:
    print_section("STEP 5: Compute SHA256SUMS.txt")

    files_to_hash: List[Path] = [stage_dir / "eval_firewall.json"]
    files_to_hash.extend(sorted((stage_dir / "manifests").glob("*.jsonl")))
    files_to_hash.extend(sorted((stage_dir / "checkpoints").glob("*.nemo")))
    files_to_hash.extend(sorted((stage_dir / "shards").glob("audio_shard_*.tar")))

    checksum_map: Dict[str, Tuple[str, int]] = {}
    lines: List[str] = []
    start_time = time.time()

    for file_path in files_to_hash:
        rel_path = file_path.relative_to(stage_dir).as_posix()
        file_start = time.time()
        digest = compute_sha256(file_path)
        size = file_path.stat().st_size
        checksum_map[rel_path] = (digest, size)
        lines.append(f"{digest}  {rel_path}\n")
        print(
            f"  {digest[:16]}...  {rel_path:<42} {format_bytes(size)}  "
            f"({time.time() - file_start:.1f}s)",
            flush=True,
        )

    checksum_path = stage_dir / "SHA256SUMS.txt"
    tmp_path = checksum_path.with_suffix(".txt.tmp")
    tmp_path.write_text("".join(lines), encoding="utf-8")
    tmp_path.replace(checksum_path)
    print(
        f"\n  Wrote {checksum_path} ({len(lines)} entries, elapsed {time.time() - start_time:.1f}s)",
        flush=True,
    )
    return checksum_map


def write_readme(
    stage_dir: Path,
    manifest_stats: List[Dict[str, object]],
    shard_infos: List[Dict[str, object]],
    checksum_map: Dict[str, Tuple[str, int]],
    repo_id: str,
) -> None:
    print_section("STEP 6: Write data/vast_stage/README.md")

    total_clips = sum(int(s["clip_count"]) for s in manifest_stats)
    total_hours = sum(float(s["total_hours"]) for s in manifest_stats)
    total_le_25 = sum(int(s["clips_le_25s"]) for s in manifest_stats)
    total_hours_le_25 = sum(float(s["hours_le_25s"]) for s in manifest_stats)
    total_tar_bytes = sum(int(s["tar_bytes"]) for s in shard_infos)

    manifest_rows = "\n".join(
        f"| `{s['manifest']}` | {int(s['clip_count']):,} | "
        f"{float(s['total_hours']):.2f} | {int(s['clips_le_25s']):,} | "
        f"{float(s['hours_le_25s']):.2f} |"
        for s in manifest_stats
    )
    shard_rows = "\n".join(
        f"| `shards/{s['name']}` | {int(s['clip_count']):,} | "
        f"{int(s['tar_bytes']):,} | {int(s['tar_bytes']) / (1000**3):.2f} GB |"
        for s in shard_infos
    )
    checkpoint_rows = "\n".join(
        f"| `{rel}` | {size:,} | {size / (1000**3):.2f} GB | `{digest[:16]}...` |"
        for rel, (digest, size) in sorted(checksum_map.items())
        if rel.startswith("checkpoints/")
    )

    readme_text = f"""# Gujarati ASR Run 5 Staging Bundle (`{repo_id}`)

Private staging bundle for Run 5 training on Vast.ai.

- **Included audio sources:** `fleurs`, `fleurs_val`, `kathbath`, `indicvoices`
  (only the `.flac` clips referenced by the 6 manifests below).
- **Excluded:** `shrutilipi` (dropped from clean training), any unreferenced
  `.flac` clips not present in the 6 manifests, and `data/lm/guj_bpe8_mega.{{arpa,nemo}}`
  (`330 MB` / `308 MB`, kept local on RazerM for free post-training evaluation).
- **Shard format:** Uncompressed PAX `.tar` archives (`audio/<source>/...` paths)
  because `.flac` files are already compressed.
- **Portable manifest placeholder:** `__DATA_ROOT__` (replaces
  `/home/meghm/guj-asr/data/full_manifest`).
- **Total staged bundle:** `~29.95 GB / 27.90 GiB` (6 tar shards `24.49 GB / 22.81 GiB`
  wrapping `24.13 GB / 22.48 GiB` raw `.flac` + 3 `.nemo` checkpoints `5.39 GB / 5.02 GiB`
  + 6 manifests `74.8 MB` + `eval_firewall.json` `1.29 MB`).

## Manifest Summary

| Manifest | Clips | Total Hours | Clips <= 25.0s | Hours <= 25.0s |
| --- | ---: | ---: | ---: | ---: |
{manifest_rows}
| **Total (sum across 6 files)** | **{total_clips:,}** | **{total_hours:.2f}** | **{total_le_25:,}** | **{total_hours_le_25:.2f}** |

## Audio Shards

Total tar archive size: **{total_tar_bytes:,} bytes ({total_tar_bytes / (1000**3):.2f} GB / {total_tar_bytes / (1024**3):.2f} GiB)**.

| Shard | Clips | Bytes | Size (GB) |
| --- | ---: | ---: | ---: |
{shard_rows}

## Checkpoints

- `checkpoints/run3_best.nemo` is the **Run 5 starting checkpoint**.
- `checkpoints/ep0_half.nemo` is the clean 0-drift backup init.
- `checkpoints/SraVaani-nemo-checkpoint.nemo` is kept for WiSE-FT vs Run 0.

| Path | Bytes | Size (GB) | SHA-256 (prefix) |
| --- | ---: | ---: | --- |
{checkpoint_rows}

Full SHA-256 checksums for every shard, manifest, `eval_firewall.json`, and
checkpoint are recorded in `SHA256SUMS.txt`.

## Vast.ai Download, Verification, and Extraction

Prefer running `bash scripts/run_vast.sh` (handles all steps below automatically).
Manual equivalent (requires `hf auth login` for this private repo):

```bash
export HF_HUB_DISABLE_XET=1
export STAGE_DIR=/workspace/guj_data/hf_stage
export DATA_ROOT=/workspace/guj_data/extracted

mkdir -p "$STAGE_DIR" "$DATA_ROOT/manifests"

hf download {repo_id} \\
  --repo-type dataset \\
  --exclude "outputs/**" \\
  --local-dir "$STAGE_DIR"

cd "$STAGE_DIR" && sha256sum -c SHA256SUMS.txt

for shard in "$STAGE_DIR"/shards/audio_shard_*.tar; do
  tar -xf "$shard" -C "$DATA_ROOT"
done

for m in "$STAGE_DIR"/manifests/*.jsonl; do
  name=$(basename "$m")
  python3 -c 'import sys; src, dst, root = sys.argv[1:4]; open(dst, "w", encoding="utf-8").write(open(src, encoding="utf-8").read().replace("__DATA_ROOT__", root))' "$m" "$DATA_ROOT/manifests/$name" "$DATA_ROOT"
done
```
"""
    readme_path = stage_dir / "README.md"
    readme_path.write_text(readme_text, encoding="utf-8")
    print(f"  Wrote {readme_path} ({format_bytes(readme_path.stat().st_size)})", flush=True)


def collect_upload_files(stage_dir: Path) -> List[Path]:
    files: List[Path] = [
        stage_dir / "README.md",
        stage_dir / "SHA256SUMS.txt",
        stage_dir / "eval_firewall.json",
    ]
    files.extend(sorted((stage_dir / "manifests").glob("*.jsonl")))
    files.extend(sorted((stage_dir / "checkpoints").glob("*.nemo")))
    files.extend(sorted((stage_dir / "shards").glob("audio_shard_*.tar")))
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Expected staged file missing before upload: {path}")
    return files


def format_manual_upload_command(stage_dir: Path, repo_id: str) -> str:
    return (
        f"HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/stage_hf_dataset.py "
        f"--mode upload --stage-dir {stage_dir} --repo-id {repo_id}"
    )


def upload_to_hf(stage_dir: Path, repo_id: str, max_retries: int = 3) -> int:
    print_section(f"UPLOAD: Private HF Dataset Repo ({repo_id})")
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi()
    whoami = api.whoami()
    access_token_info = whoami.get("auth", {}).get("accessToken", {})
    print(f"  HF user:       {whoami.get('name')}", flush=True)
    print(f"  Auth type:     {whoami.get('auth', {}).get('type')}", flush=True)
    print(f"  Token role:    {access_token_info.get('role')}", flush=True)
    if "fineGrained" in access_token_info:
        print(f"  Fine-grained:  {access_token_info.get('fineGrained')}", flush=True)

    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )
        print(f"  Repo ready (private requested): {repo_id}", flush=True)
    except HfHubHTTPError as exc:
        status_code = getattr(exc.response, "status_code", None)
        print(f"\n  ERROR creating/accessing repo {repo_id}: HTTP {status_code}", flush=True)
        print(f"  Details: {exc}", flush=True)
        if status_code in (401, 403):
            print(
                "\n  Token lacks write permission to create/upload this private dataset repo.",
                flush=True,
            )
            print(
                "  After granting Write access on Hugging Face, run:\n"
                f"    {format_manual_upload_command(stage_dir, repo_id)}",
                flush=True,
            )
        return 2

    # Mandatory privacy gate before uploading a single byte.
    repo_info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    if repo_info.private is not True:
        raise RuntimeError(
            f"ABORTING UPLOAD: {repo_id} private={repo_info.private!r} (must be True)!"
        )
    print(f"  PRIVACY GATE PASSED: api.dataset_info({repo_id}).private is True", flush=True)

    remote_sizes: Dict[str, Optional[int]] = {
        sibling.rfilename: sibling.size for sibling in (repo_info.siblings or [])
    }

    upload_files = collect_upload_files(stage_dir)
    total_bytes = sum(p.stat().st_size for p in upload_files)
    print(
        f"  Files to ensure uploaded: {len(upload_files)} ({format_bytes(total_bytes)})",
        flush=True,
    )

    for idx, local_path in enumerate(upload_files, start=1):
        rel_path = local_path.relative_to(stage_dir).as_posix()
        local_size = local_path.stat().st_size
        if rel_path in remote_sizes and remote_sizes[rel_path] == local_size:
            # Always refresh small text metadata files to keep README/checksums current.
            if rel_path not in ("README.md", "SHA256SUMS.txt"):
                print(
                    f"  [{idx}/{len(upload_files)}] SKIP (already matched {local_size:,} B): "
                    f"{rel_path}",
                    flush=True,
                )
                continue

        for attempt in range(1, max_retries + 1):
            start_time = time.time()
            try:
                print(
                    f"  [{idx}/{len(upload_files)}] Uploading {rel_path} "
                    f"({format_bytes(local_size)}, attempt {attempt}/{max_retries})...",
                    flush=True,
                )
                api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=rel_path,
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"Upload {rel_path}",
                )
                elapsed = time.time() - start_time
                rate_mbs = (local_size / (1000**2)) / max(elapsed, 1e-6)
                print(
                    f"    done in {elapsed:.1f}s ({rate_mbs:.2f} MB/s)",
                    flush=True,
                )
                break
            except HfHubHTTPError as exc:
                status_code = getattr(exc.response, "status_code", None)
                print(f"    HTTP {status_code} on {rel_path}: {exc}", flush=True)
                if status_code in (401, 403):
                    print(
                        "\n  Token lacks write permission to upload files.\n"
                        "  After granting Write access on Hugging Face, run:\n"
                        f"    {format_manual_upload_command(stage_dir, repo_id)}",
                        flush=True,
                    )
                    return 2
                if attempt == max_retries:
                    raise
                sleep_s = 5 * attempt
                print(f"    retrying in {sleep_s}s...", flush=True)
                time.sleep(sleep_s)
            except Exception as exc:
                print(f"    error on {rel_path}: {exc}", flush=True)
                if attempt == max_retries:
                    raise
                sleep_s = 5 * attempt
                print(f"    retrying in {sleep_s}s...", flush=True)
                time.sleep(sleep_s)

    print_section(f"VERIFY REMOTE: {repo_id}")
    final_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    final_info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    if final_info.private is not True:
        raise RuntimeError(f"POST-UPLOAD PRIVACY FAILURE: private={final_info.private!r}")
    print(f"  Remote private: {final_info.private}", flush=True)

    final_remote_sizes: Dict[str, Optional[int]] = {
        sibling.rfilename: sibling.size for sibling in (final_info.siblings or [])
    }

    mismatches: List[str] = []
    for local_path in upload_files:
        rel_path = local_path.relative_to(stage_dir).as_posix()
        local_size = local_path.stat().st_size
        in_list = rel_path in final_files
        remote_size = final_remote_sizes.get(rel_path)
        ok = in_list and remote_size == local_size
        status = "MATCH" if ok else "MISMATCH"
        print(
            f"  [{status:<8}] {rel_path:<42} local={local_size:>13,}  remote={remote_size}",
            flush=True,
        )
        if not ok:
            mismatches.append(f"{rel_path}: local={local_size} remote={remote_size} in_list={in_list}")

    if mismatches:
        raise RuntimeError(f"Remote verification failed:\n  " + "\n  ".join(mismatches))

    print(
        f"\n  REMOTE VERIFICATION PASSED: all {len(upload_files)} files match exact byte sizes "
        f"and repo private=True.",
        flush=True,
    )
    return 0


def run_stage(stage_dir: Path, repo_id: str, target_shard_bytes: int) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    manifest_stats, unique_audio = inspect_and_rewrite_manifests(stage_dir)
    stage_firewall_and_checkpoints(stage_dir)
    shard_infos = pack_audio_shards(stage_dir, unique_audio, target_shard_bytes)
    verify_tar_coverage(stage_dir, shard_infos, unique_audio, manifest_stats)
    checksum_map = write_checksums(stage_dir)
    write_readme(stage_dir, manifest_stats, shard_infos, checksum_map, repo_id)
    print_section("LOCAL STAGING COMPLETE")
    print(f"  Stage directory: {stage_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage/upload Run 5 Gujarati ASR data for Vast.ai")
    parser.add_argument(
        "--mode",
        choices=("stage", "upload", "all"),
        default="stage",
        help="stage (local only), upload (HF only), or all",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=DEFAULT_STAGE_DIR,
        help=f"Local staging directory (default: {DEFAULT_STAGE_DIR})",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help=f"Private HF dataset repo id (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--target-shard-bytes",
        type=int,
        default=TARGET_SHARD_BYTES,
        help=f"Target uncompressed .tar shard size in bytes (default: {TARGET_SHARD_BYTES})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode in ("stage", "all"):
        run_stage(args.stage_dir.resolve(), args.repo_id, args.target_shard_bytes)
    if args.mode in ("upload", "all"):
        return upload_to_hf(args.stage_dir.resolve(), args.repo_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
