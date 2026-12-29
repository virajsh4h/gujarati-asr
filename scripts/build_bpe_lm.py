from __future__ import annotations

from array import array
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import tarfile
import tempfile
import time
from typing import Iterable
import unicodedata

import numpy as np
import sentencepiece as spm

from guj_asr.diagnostics import detect_scripts
from guj_asr.hygiene import clean_text
from guj_asr.manifest import normalize_for_firewall

DEFAULT_TOKEN_OFFSET = 100  # Must match nemo.collections.asr.parts.submodules.ngram_lm.constants
BOS_ID = 5000
EOS_ID = 5001
SHIFT_BITS = 13  # 2^13 = 8192 > 5001 (fallback dict engine)
TOK_MASK = (1 << SHIFT_BITS) - 1
COMPACT_SHIFT = 8  # 8 tokens * 8 bits = 64 bits -> single uint64!
COMPACT_MASK = (1 << COMPACT_SHIFT) - 1


@dataclass
class FlatCorpus:
    """Memory-lean flat uint16 representation of tokenized [<s> ... </s>] sentences."""

    tokens: np.ndarray  # dtype=uint16
    num_sentences: int
    total_content_tokens: int


def load_sentencepiece_from_nemo(nemo_path: Path) -> spm.SentencePieceProcessor:
    """Extract the embedded tokenizer.model from a .nemo tar archive."""
    with tarfile.open(nemo_path, "r") as archive:
        for member in archive.getmembers():
            if member.name.endswith(".model"):
                raw_bytes = archive.extractfile(member).read()
                return spm.SentencePieceProcessor(model_proto=raw_bytes)
    raise FileNotFoundError(f"No SentencePiece .model found inside {nemo_path}")


def _load_blocked_texts(firewall_path: Path | None) -> set[str]:
    if firewall_path is None or not firewall_path.exists():
        return set()
    fw_data = json.loads(firewall_path.read_text(encoding="utf-8"))
    # Normalize cached firewall strings too? No — eval_firewall.json is already normalized,
    # keeping exact set lookup keeps loading instant and mirrors EvalFirewall.is_leaked().
    return set(fw_data.get("blocked_texts_ge3", []))


def _filter_and_encode_line(
    raw_text: str,
    tokenizer: spm.SentencePieceProcessor,
    blocked_ge3: set[str],
    seen_hashes: set[bytes],
    dedup: bool,
    stats: Counter[str],
) -> list[int] | None:
    """Clean, firewall-check, script/digit/<unk>-filter, dedup, and tokenize one line."""
    text = clean_text(raw_text)
    if not text:
        stats["empty"] += 1
        return None
    # Use normalize_for_firewall (Gujarati->ASCII digits + .lower() + clean_text) so this
    # matches EvalFirewall.is_leaked() verbatim — clean_text alone misses digit/case leaks!
    fw_norm = normalize_for_firewall(raw_text)
    if len(fw_norm.split()) >= 3 and fw_norm in blocked_ge3:
        stats["fw"] += 1
        return None
    if detect_scripts(text):
        stats["script"] += 1
        return None
    # Also normalize with NFKC and reject any Unicode numeric category (e.g. Nl Roman
    # numerals Ⅰ/Ⅴ/Ⅹ, No fractions/superscripts) — NFKC decomposes Ⅰ/Ⅴ/Ⅹ to Latin I/V/X!
    nfkc = unicodedata.normalize("NFKC", text)
    if detect_scripts(nfkc):
        stats["script"] += 1
        return None
    if any(ch.isdigit() or unicodedata.category(ch).startswith("N") for ch in nfkc):
        stats["digit"] += 1
        return None
    if dedup:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=12).digest()
        if digest in seen_hashes:
            stats["dup"] += 1
            return None
        seen_hashes.add(digest)
    ids = tokenizer.encode(text)
    if not ids:
        stats["empty"] += 1
        return None
    if 0 in ids:
        stats["unk"] += 1
        return None
    return ids


def _iter_raw_texts(
    manifest_paths: list[Path],
    text_files: list[Path],
    max_external_lines: int | None = None,
) -> Iterable[str]:
    for path in manifest_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                yield json.loads(line)["text"]
    ext_seen = 0
    for path in text_files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if max_external_lines is not None and ext_seen >= max_external_lines:
                    return
                stripped = line.strip()
                if not stripped:
                    continue
                ext_seen += 1
                yield stripped


def load_corpus_flat(
    manifest_paths: list[Path],
    tokenizer: spm.SentencePieceProcessor,
    firewall_path: Path | None,
    text_files: list[Path] | None = None,
    dedup: bool = True,
    max_external_lines: int | None = None,
    seen_hashes: set[bytes] | None = None,
    label: str = "CORPUS",
) -> FlatCorpus:
    """Load JSONL manifests and/or plain-text lines into a compact uint16 FlatCorpus."""
    blocked_ge3 = _load_blocked_texts(firewall_path)
    if seen_hashes is None:
        seen_hashes = set()
    stats: Counter[str] = Counter()
    buf = array("H")
    num_sents = 0
    total_content = 0

    t0 = time.perf_counter()
    for raw_text in _iter_raw_texts(manifest_paths, text_files or [], max_external_lines=max_external_lines):
        ids = _filter_and_encode_line(raw_text, tokenizer, blocked_ge3, seen_hashes, dedup, stats)
        if ids is None:
            continue
        buf.append(BOS_ID)
        buf.extend(ids)
        buf.append(EOS_ID)
        num_sents += 1
        total_content += len(ids)

    tokens = np.frombuffer(buf, dtype=np.uint16).copy()
    print(
        f"[{label}] Loaded {num_sents:,} sentences, {total_content:,} content tokens "
        f"(skipped: dup={stats['dup']:,}, fw={stats['fw']:,}, script={stats['script']:,}, "
        f"digit={stats['digit']:,}, unk={stats['unk']:,}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return FlatCorpus(tokens=tokens, num_sentences=num_sents, total_content_tokens=total_content)


def load_unique_sentences(
    manifest_paths: list[Path],
    tokenizer: spm.SentencePieceProcessor,
    firewall_path: Path | None,
    dedup: bool = True,
    text_files: list[Path] | None = None,
    max_external_lines: int | None = None,
) -> list[list[int]]:
    """Read manifests/text files into list[list[int]] (convenience wrapper for tests/small runs)."""
    corpus = load_corpus_flat(
        manifest_paths=manifest_paths,
        tokenizer=tokenizer,
        firewall_path=firewall_path,
        text_files=text_files,
        dedup=dedup,
        max_external_lines=max_external_lines,
    )
    sentences: list[list[int]] = []
    cur: list[int] = []
    for tok in corpus.tokens.tolist():
        cur.append(tok)
        if tok == EOS_ID:
            sentences.append(cur)
            cur = []
    return sentences


def sentences_to_flat(sentences: list[list[int]]) -> FlatCorpus:
    """Pack list[list[int]] sentences (already wrapped in BOS/EOS) into FlatCorpus."""
    buf = array("H")
    content = 0
    for sent in sentences:
        buf.extend(sent)
        content += max(len(sent) - 2, 0)
    return FlatCorpus(
        tokens=np.frombuffer(buf, dtype=np.uint16).copy(),
        num_sentences=len(sentences),
        total_content_tokens=content,
    )


def encode_ngram(tokens: tuple[int, ...]) -> int:
    code = 0
    for tok in tokens:
        code = (code << SHIFT_BITS) | tok
    return code


def decode_ngram(code: int, order: int) -> tuple[int, ...]:
    out = [0] * order
    for idx in range(order - 1, -1, -1):
        out[idx] = code & TOK_MASK
        code >>= SHIFT_BITS
    return tuple(out)


def decode_compact_ngram(code: int, order: int, compact_to_tok: np.ndarray) -> tuple[int, ...]:
    out = [0] * order
    for idx in range(order - 1, -1, -1):
        out[idx] = int(compact_to_tok[code & COMPACT_MASK])
        code >>= COMPACT_SHIFT
    return tuple(out)


def token_to_arpa_sym(tok_id: int, token_offset: int) -> str:
    if tok_id == BOS_ID:
        return "<s>"
    if tok_id == EOS_ID:
        return "</s>"
    return chr(tok_id + token_offset)


def _discounts_from_buckets(n1: int, n2: int, n3: int, n4: int) -> tuple[float, float, float]:
    """Chen & Goodman (1998) Modified Kneser-Ney discounts (D1, D2, D3+)."""
    if n1 == 0 or n2 == 0:
        return (0.5, 0.5, 0.5)
    y = n1 / (n1 + 2.0 * n2)
    d1 = 1.0 - 2.0 * y * (n2 / n1)
    d2 = 2.0 - 3.0 * y * (n3 / n2) if n3 > 0 else 1.0
    d3 = 3.0 - 4.0 * y * (n4 / n3) if (n3 > 0 and n4 > 0) else 1.5

    # Guard against sparse edge cases where empirical discount leaves [0, r).
    d1 = min(max(d1, 0.05), 0.99)
    d2 = min(max(d2, 0.05), 1.99)
    d3 = min(max(d3, 0.05), 2.99)
    return (d1, d2, d3)


def compute_discounts(counts: dict[int, int]) -> tuple[float, float, float]:
    n1 = n2 = n3 = n4 = 0
    for cnt in counts.values():
        if cnt == 1:
            n1 += 1
        elif cnt == 2:
            n2 += 1
        elif cnt == 3:
            n3 += 1
        elif cnt == 4:
            n4 += 1
    return _discounts_from_buckets(n1, n2, n3, n4)


def compute_discounts_array(counts: np.ndarray) -> tuple[float, float, float]:
    n1 = int(np.count_nonzero(counts == 1))
    n2 = int(np.count_nonzero(counts == 2))
    n3 = int(np.count_nonzero(counts == 3))
    n4 = int(np.count_nonzero(counts == 4))
    return _discounts_from_buckets(n1, n2, n3, n4)


def count_raw_for_order(sentences: list[list[int]], order: int) -> dict[int, int]:
    """Count all n-grams of exact `order` using 13-bit integer packing."""
    counts: Counter[int] = Counter()
    mask = (1 << (SHIFT_BITS * order)) - 1
    for sent in sentences:
        if len(sent) < order:
            continue
        code = 0
        for idx, tok in enumerate(sent):
            code = ((code << SHIFT_BITS) | tok) & mask
            if idx >= order - 1:
                counts[code] += 1
    return dict(counts)


def safe_log10(prob: float) -> float:
    return math.log10(max(prob, 1e-12))


def _rle_sorted_uint64(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run-length encode a sorted 1D uint64 array into (unique_codes, uint32_counts)."""
    if arr.size == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    arr.sort()
    is_new = np.empty(arr.size, dtype=bool)
    is_new[0] = True
    is_new[1:] = arr[1:] != arr[:-1]
    starts = np.flatnonzero(is_new)
    uniq = arr[starts].copy()
    counts = np.diff(np.append(starts, arr.size)).astype(np.uint32)
    return uniq, counts


def _sorted_lookup(sorted_keys: np.ndarray, values: np.ndarray, queries: np.ndarray, default: float | int) -> np.ndarray:
    """Vectorized lookup into a sorted uint64 array."""
    if sorted_keys.size == 0:
        return np.full(queries.shape, default, dtype=values.dtype)
    pos = np.searchsorted(sorted_keys, queries)
    clipped = np.minimum(pos, sorted_keys.size - 1)
    found = (pos < sorted_keys.size) & (sorted_keys[clipped] == queries)
    return np.where(found, values[clipped], default)


def _compute_backoff_weights(
    sum_high: np.ndarray,
    sum_low: np.ndarray,
    has_kept: np.ndarray,
    fallback_gamma: np.ndarray | float,
) -> np.ndarray:
    """Compute exact pruned ARPA backoff weights alpha(h) without biasing prob_sum > 1.0."""
    rem_high = 1.0 - sum_high
    rem_low = 1.0 - sum_low
    # If rem_high <= 1e-12 while rem_low > 1e-12, fall back to 1e-10 (NOT 1.0 or gamma!).
    return np.where(
        ~has_kept,
        1.0,
        np.where(
            rem_low > 1e-12,
            np.where(
                rem_high > 1e-12,
                np.maximum(rem_high / np.maximum(rem_low, 1e-12), 1e-10),
                1e-10,
            ),
            np.maximum(fallback_gamma, 1e-10),
        ),
    )


def _merge_disjoint_sorted(
    codes_a: np.ndarray,
    counts_a: np.ndarray,
    codes_b: np.ndarray,
    counts_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge two strictly sorted, disjoint (uint64, uint32) arrays."""
    if codes_b.size == 0:
        return codes_a, counts_a
    if codes_a.size == 0:
        return codes_b, counts_b
    codes = np.concatenate([codes_a, codes_b])
    counts = np.concatenate([counts_a, counts_b])
    order = np.argsort(codes, kind="mergesort")
    return codes[order], counts[order]


def _count_raw_compact_order(
    toks_c: np.ndarray,
    order: int,
    eos_c: int,
    num_compact: int,
    max_chunk_items: int = 12_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized banded uint64 n-gram counting with tiny peak RAM."""
    n = toks_c.size
    if order == 1:
        bc = np.bincount(toks_c, minlength=num_compact + 1).astype(np.uint32)
        nz = np.flatnonzero(bc).astype(np.uint64)
        return nz, bc[nz]
    if n < order:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)

    m = n - order + 1
    # A window toks_c[i : i+order] stays inside a single sentence iff none of its first
    # (order - 1) tokens is EOS.
    valid = toks_c[:m] != eos_c
    for j in range(1, order - 1):
        valid &= toks_c[j : j + m] != eos_c

    valid_idx = np.flatnonzero(valid)
    del valid
    if valid_idx.size == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)

    num_bands = max(1, math.ceil(valid_idx.size / max_chunk_items))
    # Partition by first token tok0 -> disjoint sorted bands (concatenate stays globally sorted!).
    edges = np.linspace(1, num_compact + 1, num_bands + 1, dtype=np.int32)
    first_tok = toks_c[valid_idx]

    uniq_parts: list[np.ndarray] = []
    cnt_parts: list[np.ndarray] = []
    for b in range(num_bands):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if lo >= hi:
            continue
        band_idx = valid_idx[(first_tok >= lo) & (first_tok < hi)]
        if band_idx.size == 0:
            continue
        codes = toks_c[band_idx].astype(np.uint64)
        for j in range(1, order):
            codes <<= COMPACT_SHIFT
            codes |= toks_c[band_idx + j]
        u, c = _rle_sorted_uint64(codes)
        del codes, band_idx
        uniq_parts.append(u)
        cnt_parts.append(c)

    if len(uniq_parts) == 1:
        return uniq_parts[0], cnt_parts[0]
    return np.concatenate(uniq_parts), np.concatenate(cnt_parts)


def _compute_kn_suffix_counts(
    higher_codes: np.ndarray,
    order: int,
    max_chunk_items: int = 12_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Count unique left contexts for each `order`-gram suffix from sorted `order+1` codes."""
    suffix_mask = np.uint64((1 << (COMPACT_SHIFT * order)) - 1)
    suffixes = higher_codes & suffix_mask
    if suffixes.size <= max_chunk_items:
        return _rle_sorted_uint64(suffixes)

    # Band by top byte of suffix so we sort tiny slices in-place.
    shift = COMPACT_SHIFT * (order - 1)
    top_bytes = (suffixes >> shift).astype(np.uint8)
    uniq_vals = np.unique(top_bytes)
    num_bands = max(1, math.ceil(suffixes.size / max_chunk_items))
    band_groups = np.array_split(uniq_vals, num_bands)

    uniq_parts: list[np.ndarray] = []
    cnt_parts: list[np.ndarray] = []
    for grp in band_groups:
        if grp.size == 0:
            continue
        lo, hi = int(grp[0]), int(grp[-1])
        sub = suffixes[(top_bytes >= lo) & (top_bytes <= hi)].copy()
        u, c = _rle_sorted_uint64(sub)
        uniq_parts.append(u)
        cnt_parts.append(c)
    return np.concatenate(uniq_parts), np.concatenate(cnt_parts)


def _build_mkn_compact_uint64(
    corpus: FlatCorpus,
    max_order: int,
    min_counts: list[int],
    out_arpa: Path,
    unk_mass: float = 1e-6,
    token_offset: int = DEFAULT_TOKEN_OFFSET,
) -> dict[int, int]:
    """RAM-lean vectorized MKN builder using uint64 compact codes + temp .npy spill."""
    t_start = time.perf_counter()
    unique_toks = np.unique(corpus.tokens)
    if unique_toks.size > 255 or max_order > 8:
        raise ValueError("Compact uint64 engine requires <=255 unique tokens and order <=8")

    max_tok_id = int(unique_toks[-1])
    lut = np.zeros(max_tok_id + 1, dtype=np.uint8)
    lut[unique_toks] = np.arange(1, unique_toks.size + 1, dtype=np.uint8)
    compact_to_tok = np.zeros(unique_toks.size + 1, dtype=np.int32)
    compact_to_tok[1:] = unique_toks
    num_compact = int(unique_toks.size)
    bos_c = int(lut[BOS_ID])
    eos_c = int(lut[EOS_ID])

    toks_c = lut[corpus.tokens]
    print(
        f"---- BUILDING MKN {max_order}-GRAM ARPA [compact uint64, {num_compact} active toks] "
        f"(min_counts={min_counts}) ----",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="guj_lm_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # Step 1: Raw n-gram counts spilled to temp .npy (peak RAM < ~1 GiB even at 70M+ toks!).
        for order in range(1, max_order + 1):
            t0 = time.perf_counter()
            codes, counts = _count_raw_compact_order(toks_c, order, eos_c, num_compact)
            np.save(tmp_dir / f"raw_{order}_c.npy", codes)
            np.save(tmp_dir / f"raw_{order}_n.npy", counts)
            print(f"  counted raw order={order}: {codes.size:10,} unique ({time.perf_counter()-t0:.1f}s)", flush=True)
            del codes, counts
        del toks_c

        # Step 2: Kneser-Ney continuation counts top-down (top order = raw).
        for order in range(max_order - 1, 0, -1):
            t0 = time.perf_counter()
            higher_codes = np.load(tmp_dir / f"raw_{order + 1}_c.npy")
            cont_c, cont_n = _compute_kn_suffix_counts(higher_codes, order)
            del higher_codes

            raw_c = np.load(tmp_dir / f"raw_{order}_c.npy")
            raw_n = np.load(tmp_dir / f"raw_{order}_n.npy")
            bos_shift = COMPACT_SHIFT * (order - 1)
            bos_mask = (raw_c >> bos_shift) == bos_c
            kn_c, kn_n = _merge_disjoint_sorted(cont_c, cont_n, raw_c[bos_mask], raw_n[bos_mask])
            del cont_c, cont_n, raw_c, raw_n
            np.save(tmp_dir / f"kn_{order}_c.npy", kn_c)
            np.save(tmp_dir / f"kn_{order}_n.npy", kn_n)
            print(f"  computed KN order={order}: {kn_c.size:10,} entries ({time.perf_counter()-t0:.1f}s)", flush=True)
            del kn_c, kn_n

        # Step 3: Base unigrams (exclude <s>).
        uni_c = np.load(tmp_dir / "kn_1_c.npy")
        uni_n = np.load(tmp_dir / "kn_1_n.npy")
        keep_uni = uni_c != bos_c
        prev_codes = uni_c[keep_uni]
        uni_n_keep = uni_n[keep_uni]
        denom_uni = int(uni_n_keep.sum(dtype=np.uint64))
        assert denom_uni > 0, "Empty unigram continuation counts!"
        prev_probs = (1.0 - unk_mass) * (uni_n_keep.astype(np.float64) / float(denom_uni))
        np.save(tmp_dir / "kept_1_c.npy", prev_codes)
        np.save(tmp_dir / "kept_1_p.npy", prev_probs)
        uni_sum = float(prev_probs.sum()) + unk_mass
        print(f"  unigrams={prev_codes.size} (+<s> +<unk>) | sum={uni_sum:.8f}", flush=True)

        prev_kept_codes = prev_codes
        bos_bo = 1.0

        # Step 4: Interpolated MKN probabilities & exact pruned backoff weights (orders 2..max_order).
        for order in range(2, max_order + 1):
            t0 = time.perf_counter()
            if order == max_order:
                kn_c = np.load(tmp_dir / f"raw_{order}_c.npy")
                kn_n = np.load(tmp_dir / f"raw_{order}_n.npy")
            else:
                kn_c = np.load(tmp_dir / f"kn_{order}_c.npy")
                kn_n = np.load(tmp_dir / f"kn_{order}_n.npy")

            # Drop any stray target == <s>
            not_bos_target = (kn_c & COMPACT_MASK) != bos_c
            if not np.all(not_bos_target):
                kn_c = kn_c[not_bos_target]
                kn_n = kn_n[not_bos_target]
            del not_bos_target

            min_c = min_counts[order - 1]
            d1, d2, d3 = compute_discounts_array(kn_n)
            print(f"  order={order}: discounts D=({d1:.4f}, {d2:.4f}, {d3:.4f}), prune min_raw={min_c}", flush=True)

            # Sorted kn_c groups equal prefix h contiguously!
            h = kn_c >> COMPACT_SHIFT
            is_new = np.empty(h.size, dtype=bool)
            is_new[0] = True
            is_new[1:] = h[1:] != h[:-1]
            grp_starts = np.flatnonzero(is_new)
            grp_h = h[grp_starts]
            grp_lens = np.diff(np.append(grp_starts, h.size))
            del h, is_new

            total_c = np.add.reduceat(kn_n.astype(np.uint64), grp_starts).astype(np.float64)
            n1 = np.add.reduceat((kn_n == 1).astype(np.int32), grp_starts)
            n2 = np.add.reduceat((kn_n == 2).astype(np.int32), grp_starts)
            n3p = np.add.reduceat((kn_n >= 3).astype(np.int32), grp_starts)
            gamma = (d1 * n1 + d2 * n2 + d3 * n3p) / total_c
            del n1, n2, n3p

            total_c_rep = np.repeat(total_c, grp_lens)
            gamma_rep = np.repeat(gamma, grp_lens)
            del grp_lens, total_c

            disc = np.where(kn_n == 1, d1, np.where(kn_n == 2, d2, d3))
            suffix_mask = np.uint64((1 << (COMPACT_SHIFT * (order - 1))) - 1)
            bo_codes = kn_c & suffix_mask
            p_low = _sorted_lookup(prev_codes, prev_probs, bo_codes, unk_mass)
            del bo_codes

            cur_probs = np.maximum(kn_n.astype(np.float64) - disc, 0.0) / total_c_rep + gamma_rep * p_low
            del disc, total_c_rep, gamma_rep, kn_n

            if order == max_order:
                raw_n = np.load(tmp_dir / f"raw_{order}_n.npy")
                kept_mask = raw_n >= min_c
                del raw_n
            else:
                raw_c = np.load(tmp_dir / f"raw_{order}_c.npy")
                raw_n = np.load(tmp_dir / f"raw_{order}_n.npy")
                matched_raw = _sorted_lookup(raw_c, raw_n, kn_c, 0)
                kept_mask = matched_raw >= min_c
                del raw_c, raw_n, matched_raw

            # Exact renormalized backoff weights alpha(h) for every kept context in order-1.
            # NOTE: do NOT cap alpha(h) at 1.0 — when discounting pushes sum_high_kept < sum_low_kept,
            # the exact normalizing alpha(h) is slightly > 1.0 (fully valid in ARPA & NeMo NGPU-LM!).
            sum_high_kept = np.add.reduceat(np.where(kept_mask, cur_probs, 0.0), grp_starts)
            sum_low_kept = np.add.reduceat(np.where(kept_mask, p_low, 0.0), grp_starts)
            has_kept = np.add.reduceat(kept_mask.astype(np.int32), grp_starts) > 0
            del p_low, grp_starts

            bo_vals = _compute_backoff_weights(sum_high_kept, sum_low_kept, has_kept, gamma)
            del sum_high_kept, sum_low_kept, has_kept, gamma

            # Align backoff weights with prev_kept_codes (default 1.0 if context has no children).
            prev_bo = _sorted_lookup(grp_h, bo_vals, prev_kept_codes, 1.0)
            np.save(tmp_dir / f"bo_{order - 1}.npy", prev_bo)
            if order == 2:
                bos_pos = np.searchsorted(grp_h, np.uint64(bos_c))
                if bos_pos < grp_h.size and int(grp_h[bos_pos]) == bos_c:
                    bos_bo = float(bo_vals[bos_pos])
            del prev_bo, grp_h, bo_vals

            kept_c = kn_c[kept_mask]
            kept_p = cur_probs[kept_mask]
            del kept_mask

            # Verify exact prefix & suffix closure on surviving n-grams.
            prefs = kept_c >> COMPACT_SHIFT
            pref_pos = np.searchsorted(prev_kept_codes, prefs)
            pref_ok = (pref_pos < prev_kept_codes.size) & (prev_kept_codes[np.minimum(pref_pos, prev_kept_codes.size - 1)] == prefs)
            if order == 2:
                pref_ok |= prefs == bos_c
            if not np.all(pref_ok):
                raise AssertionError(f"Prefix closure violation at order {order}!")
            del prefs, pref_pos, pref_ok

            non_eos = (kept_c & COMPACT_MASK) != eos_c
            suffs = kept_c[non_eos] & suffix_mask
            if suffs.size > 0:
                suff_pos = np.searchsorted(prev_kept_codes, suffs)
                suff_ok = (suff_pos < prev_kept_codes.size) & (
                    prev_kept_codes[np.minimum(suff_pos, prev_kept_codes.size - 1)] == suffs
                )
                if not np.all(suff_ok):
                    raise AssertionError(f"Suffix closure violation at order {order}!")
                del suff_pos, suff_ok
            del non_eos, suffs

            np.save(tmp_dir / f"kept_{order}_c.npy", kept_c)
            np.save(tmp_dir / f"kept_{order}_p.npy", kept_p)
            kept_count = int(kept_c.size)
            total_kn = int(kn_c.size)

            if order < max_order:
                prev_codes = kn_c
                prev_probs = cur_probs
                prev_kept_codes = kept_c
            else:
                del prev_codes, prev_probs, kn_c, cur_probs, prev_kept_codes
            del kept_p

            # Delete consumed temp files to keep /tmp tidy.
            for fname in (f"raw_{order}_c.npy", f"raw_{order}_n.npy", f"kn_{order}_c.npy", f"kn_{order}_n.npy"):
                fpath = tmp_dir / fname
                if fpath.exists():
                    fpath.unlink()

            print(
                f"  order={order}: kept={kept_count:10,} / {total_kn:10,} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

        # Step 5: Stream ARPA out from kept_*.npy + bo_*.npy.
        kept_1_c = np.load(tmp_dir / "kept_1_c.npy")
        kept_1_p = np.load(tmp_dir / "kept_1_p.npy")
        bo_1 = np.load(tmp_dir / "bo_1.npy")

        order_counts: dict[int, int] = {1: int(kept_1_c.size) + 2}
        for order in range(2, max_order + 1):
            order_counts[order] = int(np.load(tmp_dir / f"kept_{order}_c.npy", mmap_mode="r").shape[0])

        out_arpa.parent.mkdir(parents=True, exist_ok=True)
        print(f"Writing ARPA to {out_arpa} ...", flush=True)
        t_write = time.perf_counter()

        sym_lut = [
            token_to_arpa_sym(int(compact_to_tok[i]), token_offset) if i > 0 else "<unk>"
            for i in range(num_compact + 1)
        ]

        with out_arpa.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as handle:
            handle.write("\\data\\\n")
            for order in range(1, max_order + 1):
                handle.write(f"ngram {order}={order_counts[order]}\n")

            handle.write("\n\\1-grams:\n")
            handle.write(f"{safe_log10(unk_mass):.6f}\t<unk>\t0.000000\n")
            handle.write(f"-99.000000\t<s>\t{safe_log10(bos_bo):.6f}\n")
            eos_idx = np.flatnonzero(kept_1_c == eos_c)
            if eos_idx.size > 0:
                handle.write(f"{safe_log10(float(kept_1_p[eos_idx[0]])):.6f}\t</s>\n")
            for i in range(kept_1_c.size):
                c_id = int(kept_1_c[i])
                if c_id == eos_c:
                    continue
                handle.write(
                    f"{safe_log10(float(kept_1_p[i])):.6f}\t{sym_lut[c_id]}\t{safe_log10(float(bo_1[i])):.6f}\n"
                )
            del kept_1_c, kept_1_p, bo_1

            for order in range(2, max_order + 1):
                handle.write(f"\n\\{order}-grams:\n")
                k_c = np.load(tmp_dir / f"kept_{order}_c.npy")
                k_p = np.load(tmp_dir / f"kept_{order}_p.npy")
                k_bo = np.load(tmp_dir / f"bo_{order}.npy") if order < max_order else None
                shifts = [COMPACT_SHIFT * s for s in range(order - 1, -1, -1)]
                k_c_list = k_c.tolist()
                k_p_list = k_p.tolist()
                k_bo_list = k_bo.tolist() if k_bo is not None else None
                lines_buf: list[str] = []
                for idx, code in enumerate(k_c_list):
                    syms = " ".join(sym_lut[(code >> sh) & COMPACT_MASK] for sh in shifts)
                    lp = math.log10(max(k_p_list[idx], 1e-12))
                    if k_bo_list is not None and (code & COMPACT_MASK) != eos_c:
                        lbo = math.log10(max(k_bo_list[idx], 1e-12))
                        lines_buf.append(f"{lp:.6f}\t{syms}\t{lbo:.6f}\n")
                    else:
                        lines_buf.append(f"{lp:.6f}\t{syms}\n")
                    if len(lines_buf) >= 100_000:
                        handle.writelines(lines_buf)
                        lines_buf.clear()
                if lines_buf:
                    handle.writelines(lines_buf)
                del k_c, k_p, k_bo, k_c_list, k_p_list, k_bo_list

            handle.write("\n\\end\\\n")

    print(
        f"Done writing in {time.perf_counter()-t_write:.1f}s (total {time.perf_counter()-t_start:.1f}s)! "
        f"Counts: {order_counts}",
        flush=True,
    )
    return order_counts


def _build_mkn_dict(
    sentences: list[list[int]],
    max_order: int,
    min_counts: list[int],
    out_arpa: Path,
    unk_mass: float = 1e-6,
    token_offset: int = DEFAULT_TOKEN_OFFSET,
) -> dict[int, int]:
    """General dict-based MKN fallback (supports >255 unique tokens or order >8)."""
    t_start = time.perf_counter()
    print(f"---- BUILDING MKN {max_order}-GRAM ARPA [dict fallback] (min_counts={min_counts}) ----", flush=True)

    raw_counts: dict[int, dict[int, int]] = {}
    for order in range(1, max_order + 1):
        t0 = time.perf_counter()
        raw_counts[order] = count_raw_for_order(sentences, order)
        print(f"  counted raw order={order}: {len(raw_counts[order]):9,} unique ({time.perf_counter()-t0:.1f}s)", flush=True)

    kn_counts: dict[int, dict[int, int]] = {max_order: raw_counts[max_order]}
    for order in range(max_order - 1, 0, -1):
        t0 = time.perf_counter()
        suffix_mask = (1 << (SHIFT_BITS * order)) - 1
        bos_shift = SHIFT_BITS * (order - 1)
        cont: dict[int, int] = defaultdict(int)
        for higher_code in raw_counts[order + 1]:
            cont[higher_code & suffix_mask] += 1
        for code, raw_c in raw_counts[order].items():
            if (code >> bos_shift) == BOS_ID:
                cont[code] = raw_c
        kn_counts[order] = dict(cont)
        print(f"  computed KN order={order}: {len(kn_counts[order]):9,} entries ({time.perf_counter()-t0:.1f}s)", flush=True)

    uni_kn = kn_counts[1]
    denom_uni = sum(c for tok, c in uni_kn.items() if tok != BOS_ID)
    assert denom_uni > 0, "Empty unigram continuation counts!"
    probs: dict[int, dict[int, float]] = {
        1: {tok: (1.0 - unk_mass) * (c / denom_uni) for tok, c in uni_kn.items() if tok != BOS_ID}
    }
    uni_sum = sum(probs[1].values()) + unk_mass
    print(f"  unigrams={len(probs[1])} (+<s> +<unk>) | sum={uni_sum:.8f}", flush=True)

    kept_probs: dict[int, dict[int, float]] = {1: dict(probs[1])}
    backoffs: dict[int, dict[int, float]] = {order: {} for order in range(1, max_order)}

    for order in range(2, max_order + 1):
        t0 = time.perf_counter()
        cur_kn = kn_counts[order]
        cur_raw = raw_counts[order]
        prev_probs = probs[order - 1]
        min_c = min_counts[order - 1]
        d1, d2, d3 = compute_discounts(cur_kn)
        print(f"  order={order}: discounts D=({d1:.4f}, {d2:.4f}, {d3:.4f}), prune min_raw={min_c}", flush=True)

        ctx_items: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for code, c in cur_kn.items():
            h = code >> SHIFT_BITS
            w = code & TOK_MASK
            if w != BOS_ID:
                ctx_items[h].append((w, c))

        cur_probs: dict[int, float] = {}
        cur_kept: dict[int, float] = {}
        prev_order_kept = kept_probs[order - 1]
        prev_suffix_mask = (1 << (SHIFT_BITS * (order - 2))) - 1 if order > 2 else 0

        for h, items in ctx_items.items():
            total_c = sum(c for _, c in items)
            if total_c == 0:
                continue
            n1 = sum(1 for _, c in items if c == 1)
            n2 = sum(1 for _, c in items if c == 2)
            n3p = len(items) - n1 - n2
            gamma = (d1 * n1 + d2 * n2 + d3 * n3p) / total_c
            h_suffix = h & prev_suffix_mask if order > 2 else 0

            sum_high_kept = 0.0
            sum_low_kept = 0.0
            has_kept = False
            for w, c in items:
                disc = d1 if c == 1 else (d2 if c == 2 else d3)
                backoff_code = (h_suffix << SHIFT_BITS) | w if order > 2 else w
                p_low = prev_probs.get(backoff_code, unk_mass)
                p = max(c - disc, 0.0) / total_c + gamma * p_low
                full_code = (h << SHIFT_BITS) | w
                if order < max_order:
                    cur_probs[full_code] = p
                if cur_raw.get(full_code, 0) >= min_c:
                    cur_kept[full_code] = p
                    sum_high_kept += p
                    sum_low_kept += p_low
                    has_kept = True

            if h in prev_order_kept or (order == 2 and h == BOS_ID):
                if not has_kept:
                    backoffs[order - 1][h] = 1.0
                else:
                    rem_high = 1.0 - sum_high_kept
                    rem_low = 1.0 - sum_low_kept
                    if rem_low > 1e-12:
                        backoffs[order - 1][h] = max(rem_high / rem_low, 1e-10) if rem_high > 1e-12 else 1e-10
                    else:
                        backoffs[order - 1][h] = max(gamma, 1e-10)

        del probs[order - 1], ctx_items
        if order < max_order:
            probs[order] = cur_probs
        kept_probs[order] = cur_kept
        print(f"  order={order}: kept={len(cur_kept):9,} / {len(cur_kn):9,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del raw_counts, kn_counts, probs

    for order in range(2, max_order + 1):
        suffix_mask = (1 << (SHIFT_BITS * (order - 1))) - 1
        prev_set = kept_probs[order - 1]
        for code in kept_probs[order]:
            pref = code >> SHIFT_BITS
            if pref not in prev_set and not (order == 2 and pref == BOS_ID):
                raise AssertionError(f"Prefix closure violation at order {order}: {decode_ngram(code, order)}")
            if (code & TOK_MASK) != EOS_ID and (code & suffix_mask) not in prev_set:
                raise AssertionError(f"Suffix closure violation at order {order}: {decode_ngram(code, order)}")

    out_arpa.parent.mkdir(parents=True, exist_ok=True)
    order_counts = {1: len(kept_probs[1]) + 2}
    for order in range(2, max_order + 1):
        order_counts[order] = len(kept_probs[order])

    print(f"Writing ARPA to {out_arpa} ...", flush=True)
    with out_arpa.open("w", encoding="utf-8") as handle:
        handle.write("\\data\\\n")
        for order in range(1, max_order + 1):
            handle.write(f"ngram {order}={order_counts[order]}\n")
        handle.write("\n\\1-grams:\n")
        handle.write(f"{safe_log10(unk_mass):.6f}\t<unk>\t0.000000\n")
        handle.write(f"-99.000000\t<s>\t{safe_log10(backoffs[1].get(BOS_ID, 1.0)):.6f}\n")
        if EOS_ID in kept_probs[1]:
            handle.write(f"{safe_log10(kept_probs[1][EOS_ID]):.6f}\t</s>\n")
        for tok_id in sorted(kept_probs[1]):
            if tok_id == EOS_ID:
                continue
            sym = token_to_arpa_sym(tok_id, token_offset)
            handle.write(
                f"{safe_log10(kept_probs[1][tok_id]):.6f}\t{sym}\t{safe_log10(backoffs[1].get(tok_id, 1.0)):.6f}\n"
            )
        for order in range(2, max_order + 1):
            handle.write(f"\n\\{order}-grams:\n")
            cur_bo = backoffs.get(order, {})
            for code in sorted(kept_probs[order]):
                toks = decode_ngram(code, order)
                syms = " ".join(token_to_arpa_sym(t, token_offset) for t in toks)
                if order < max_order and toks[-1] != EOS_ID:
                    handle.write(
                        f"{safe_log10(kept_probs[order][code]):.6f}\t{syms}\t{safe_log10(cur_bo.get(code, 1.0)):.6f}\n"
                    )
                else:
                    handle.write(f"{safe_log10(kept_probs[order][code]):.6f}\t{syms}\n")
        handle.write("\n\\end\\\n")

    print(f"Done in {time.perf_counter()-t_start:.1f}s! Counts: {order_counts}", flush=True)
    return order_counts


def build_mkn_arpa(
    sentences: list[list[int]] | FlatCorpus,
    max_order: int,
    min_counts: list[int],
    out_arpa: Path,
    unk_mass: float = 1e-6,
    token_offset: int = DEFAULT_TOKEN_OFFSET,
) -> dict[int, int]:
    """Build a pruned Interpolated Modified Kneser-Ney ARPA file compatible with NeMo NGPU-LM."""
    assert len(min_counts) == max_order
    for idx in range(1, max_order):
        assert min_counts[idx] >= min_counts[idx - 1], "min_counts must be non-decreasing!"

    if isinstance(sentences, FlatCorpus):
        corpus = sentences
        unique_toks = np.unique(corpus.tokens)
        if unique_toks.size <= 255 and max_order <= 8:
            return _build_mkn_compact_uint64(corpus, max_order, min_counts, out_arpa, unk_mass, token_offset)
        # Reconstruct list[list[int]] for dict fallback
        sent_list: list[list[int]] = []
        cur: list[int] = []
        for tok in corpus.tokens.tolist():
            cur.append(tok)
            if tok == EOS_ID:
                sent_list.append(cur)
                cur = []
        return _build_mkn_dict(sent_list, max_order, min_counts, out_arpa, unk_mass, token_offset)

    corpus = sentences_to_flat(sentences)
    unique_toks = np.unique(corpus.tokens) if corpus.tokens.size > 0 else np.empty(0, dtype=np.uint16)
    if 0 < unique_toks.size <= 255 and max_order <= 8:
        return _build_mkn_compact_uint64(corpus, max_order, min_counts, out_arpa, unk_mass, token_offset)
    return _build_mkn_dict(sentences, max_order, min_counts, out_arpa, unk_mass, token_offset)


class CompactArpaLM:
    """Memory-lean parsed ARPA table supporting exact recursive backoff queries & prob-sum checks."""

    def __init__(self) -> None:
        self.sym_to_id: dict[str, int] = {}
        self.id_to_sym: list[str] = [""]
        self.bos_id = 0
        self.eos_id = 0
        self.unk_id = 0
        self.use_uint64 = True
        self.max_order = 0
        self.header_counts: dict[int, int] = {}
        self.parsed_counts: dict[int, int] = {}
        self.missing_backoffs = 0
        self.non_finite_count = 0
        self.bad_range_count = 0
        # Per order (1..max_order): sorted uint64 codes (if use_uint64) or tuple dict
        self.probs: dict[int, np.ndarray | dict[tuple[int, ...], float]] = {}
        self.backoffs: dict[int, np.ndarray | dict[tuple[int, ...], float]] = {}
        self.codes: dict[int, np.ndarray] = {}
        self.bos_bo = 1.0
        self.unk_prob = 0.0
        self.uni_prob: dict[int, float] = {}
        self.uni_bo: dict[int, float] = {}
        self.uni_sum = 0.0

    def _intern(self, sym: str) -> int:
        idx = self.sym_to_id.get(sym)
        if idx is None:
            idx = len(self.id_to_sym)
            self.sym_to_id[sym] = idx
            self.id_to_sym.append(sym)
        return idx

    @classmethod
    def load(cls, arpa_path: Path) -> "CompactArpaLM":
        lm = cls()
        order = 0
        in_data = False
        raw_codes: dict[int, list[int]] = {}
        raw_p: dict[int, list[float]] = {}
        raw_bo: dict[int, list[float]] = {}
        tuple_p: dict[int, dict[tuple[int, ...], float]] = {}
        tuple_bo: dict[int, dict[tuple[int, ...], float]] = {}
        uni_raw: list[tuple[int, float, float]] = []

        # First pass: inspect header & 1-grams to decide uint64 (<=255 syms, order<=8) vs dict.
        with arpa_path.open(encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if not s:
                    continue
                if s == "\\data\\":
                    in_data = True
                    continue
                if s.startswith("\\") and s.endswith("-grams:"):
                    in_data = False
                    order = int(s[1:].split("-")[0])
                    if order == 1:
                        continue
                    lm.max_order = max(lm.header_counts.keys())
                    lm.use_uint64 = (len(lm.id_to_sym) - 1 <= 255) and (lm.max_order <= 8)
                    break
                if in_data and s.startswith("ngram "):
                    lhs, rhs = s[6:].split("=", 1)
                    lm.header_counts[int(lhs)] = int(rhs)
                elif order == 1:
                    parts = s.split("\t")
                    if len(parts) < 2:
                        raise ValueError(f"Malformed 1-gram line: {s!r}")
                    lp = float(parts[0])
                    sym = parts[1]
                    lbo = float(parts[2]) if len(parts) >= 3 else 0.0
                    if not math.isfinite(lp) or not math.isfinite(lbo):
                        lm.non_finite_count += 1
                    p_val = 10.0 ** lp
                    bo_val = 10.0 ** lbo
                    sid = lm._intern(sym)
                    if sym == "<unk>":
                        lm.unk_id = sid
                        lm.unk_prob = p_val
                    elif sym == "<s>":
                        lm.bos_id = sid
                        lm.bos_bo = bo_val
                    elif sym == "</s>":
                        lm.eos_id = sid
                        uni_raw.append((sid, p_val, bo_val))
                    else:
                        if p_val < 0.0 or p_val > 1.0 + 1e-5:
                            lm.bad_range_count += 1
                        uni_raw.append((sid, p_val, bo_val))
                    lm.parsed_counts[1] = lm.parsed_counts.get(1, 0) + 1

        if not lm.header_counts:
            raise ValueError(f"No \\data\\ header found in {arpa_path}")
        if lm.max_order == 0:
            lm.max_order = max(lm.header_counts.keys())
            lm.use_uint64 = (len(lm.id_to_sym) - 1 <= 255) and (lm.max_order <= 8)

        for sid, p_val, bo_val in uni_raw:
            lm.uni_prob[sid] = p_val
            lm.uni_bo[sid] = bo_val
        lm.uni_sum = lm.unk_prob + sum(lm.uni_prob.values())

        # Second pass: read orders >= 2 compactly.
        order = 0
        with arpa_path.open(encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("\\") and s.endswith("-grams:"):
                    order = int(s[1:].split("-")[0])
                    if order >= 2:
                        if lm.use_uint64:
                            raw_codes[order] = []
                            raw_p[order] = []
                            raw_bo[order] = []
                        else:
                            tuple_p[order] = {}
                            tuple_bo[order] = {}
                    continue
                if s == "\\end\\":
                    break
                if order < 2:
                    continue
                parts = s.split("\t")
                if len(parts) < 2:
                    raise ValueError(f"Malformed {order}-gram line: {s!r}")
                lp = float(parts[0])
                has_bo = len(parts) >= 3
                lbo = float(parts[2]) if has_bo else 0.0
                if not math.isfinite(lp) or (has_bo and not math.isfinite(lbo)):
                    lm.non_finite_count += 1
                p_val = 10.0 ** lp
                if p_val < 0.0 or p_val > 1.0 + 1e-5:
                    lm.bad_range_count += 1
                bo_val = (10.0 ** lbo) if has_bo else math.nan
                tok_syms = parts[1].split(" ")
                if len(tok_syms) != order:
                    raise ValueError(f"Expected {order} symbols on line: {s!r}")
                tok_ids = [lm.sym_to_id[t] for t in tok_syms]
                if lm.use_uint64:
                    code = 0
                    for tid in tok_ids:
                        code = (code << COMPACT_SHIFT) | tid
                    raw_codes[order].append(code)
                    raw_p[order].append(p_val)
                    raw_bo[order].append(bo_val)
                else:
                    key = tuple(tok_ids)
                    tuple_p[order][key] = p_val
                    tuple_bo[order][key] = bo_val
                lm.parsed_counts[order] = lm.parsed_counts.get(order, 0) + 1

        if lm.use_uint64:
            for ord_k in range(2, lm.max_order + 1):
                c_arr = np.array(raw_codes.pop(ord_k, []), dtype=np.uint64)
                p_arr = np.array(raw_p.pop(ord_k, []), dtype=np.float64)
                b_arr = np.array(raw_bo.pop(ord_k, []), dtype=np.float64)
                if c_arr.size > 1 and not np.all(c_arr[:-1] <= c_arr[1:]):
                    idx = np.argsort(c_arr)
                    c_arr, p_arr, b_arr = c_arr[idx], p_arr[idx], b_arr[idx]
                lm.codes[ord_k] = c_arr
                lm.probs[ord_k] = p_arr
                lm.backoffs[ord_k] = b_arr
        else:
            lm.probs = tuple_p
            lm.backoffs = tuple_bo
        return lm

    def lookup_order(self, order: int, key: int | tuple[int, ...]) -> tuple[bool, float, float]:
        """Return (found, prob, backoff_or_nan) for an exact n-gram at `order`."""
        if order == 1:
            tid = key if isinstance(key, int) else key[0]
            if tid == self.unk_id:
                return True, self.unk_prob, 1.0
            if tid in self.uni_prob:
                return True, self.uni_prob[tid], self.uni_bo[tid]
            return False, 0.0, 1.0
        if self.use_uint64:
            arr = self.codes[order]
            k64 = np.uint64(key)
            pos = int(np.searchsorted(arr, k64))
            if pos < arr.size and arr[pos] == k64:
                return True, float(self.probs[order][pos]), float(self.backoffs[order][pos])
            return False, 0.0, math.nan
        p_map = self.probs[order]
        if key in p_map:
            return True, p_map[key], self.backoffs[order][key]
        return False, 0.0, math.nan

    def prob_code(self, order: int, code: int | tuple[int, ...]) -> float:
        """Exact ARPA probability P(w | h) via recursive backoff."""
        if order == 1:
            tid = code if isinstance(code, int) else code[0]
            return self.uni_prob.get(tid, self.unk_prob)
        found, p, _ = self.lookup_order(order, code)
        if found:
            return p
        if self.use_uint64:
            h = code >> COMPACT_SHIFT
            w = code & COMPACT_MASK
            suffix_mask = (1 << (COMPACT_SHIFT * (order - 1))) - 1
            suff = code & suffix_mask
        else:
            h = code[:-1]
            w = code[-1]
            suff = code[1:]
        bo = self.backoff_for_context(order - 1, h)
        if math.isnan(bo):
            self.missing_backoffs += 1
            bo = 1.0
        return bo * self.prob_code(order - 1, suff if order > 2 else (w if self.use_uint64 else (w,)))

    def backoff_for_context(self, ctx_order: int, ctx_key: int | tuple[int, ...]) -> float:
        if ctx_order == 1:
            tid = ctx_key if isinstance(ctx_key, int) else ctx_key[0]
            if tid == self.bos_id:
                return self.bos_bo
            return self.uni_bo.get(tid, 1.0)
        found, _, bo = self.lookup_order(ctx_order, ctx_key)
        if not found:
            return 1.0
        return bo

    def prob_sum_for_context(self, ctx_order: int, ctx_key: int | tuple[int, ...], children: list[tuple[int, float]]) -> float:
        """Exact sum_{w in V union {</s>, <unk>}} P_ARPA(w | h) in O(|children(h)|)."""
        if ctx_order == 0:
            return self.uni_sum
        bo = self.backoff_for_context(ctx_order, ctx_key)
        if math.isnan(bo):
            self.missing_backoffs += 1
            return math.nan
        # Compute suffix S(h') recursively
        if ctx_order == 1:
            s_lower = self.uni_sum
        else:
            if self.use_uint64:
                h_suff = ctx_key & ((1 << (COMPACT_SHIFT * (ctx_order - 1))) - 1)
            else:
                h_suff = ctx_key[1:]
            # Note: caller passes precomputed lookup for suffix sums via helper below when needed
            s_lower = self.prob_sum_for_context(ctx_order - 1, h_suff, self._children_of(ctx_order, h_suff))

        total = bo * s_lower
        for w, p_hw in children:
            if ctx_order == 1:
                p_low = self.uni_prob.get(w, self.unk_prob)
            elif self.use_uint64:
                p_low = self.prob_code(ctx_order, ((ctx_key & ((1 << (COMPACT_SHIFT * (ctx_order - 1))) - 1)) << COMPACT_SHIFT) | w)
            else:
                p_low = self.prob_code(ctx_order, ctx_key[1:] + (w,))
            total += p_hw - bo * p_low
        return total

    def _children_of(self, child_order: int, ctx_key: int | tuple[int, ...]) -> list[tuple[int, float]]:
        if self.use_uint64:
            arr = self.codes[child_order]
            lo_raw = int(ctx_key) << COMPACT_SHIFT
            hi_raw = (int(ctx_key) + 1) << COMPACT_SHIFT
            lo = int(np.searchsorted(arr, np.uint64(lo_raw), side="left"))
            if hi_raw >= (1 << 64):
                hi = int(arr.size)
            else:
                hi = int(np.searchsorted(arr, np.uint64(hi_raw), side="left"))
            return [(int(arr[i]) & COMPACT_MASK, float(self.probs[child_order][i])) for i in range(lo, hi)]
        out = []
        for k, p in self.probs[child_order].items():
            if k[:-1] == ctx_key:
                out.append((k[-1], p))
        return out

    def format_context(self, ctx_order: int, ctx_key: int | tuple[int, ...]) -> str:
        if ctx_order == 1:
            tid = ctx_key if isinstance(ctx_key, int) else ctx_key[0]
            return self.id_to_sym[tid]
        if self.use_uint64:
            return " ".join(
                self.id_to_sym[(ctx_key >> (COMPACT_SHIFT * s)) & COMPACT_MASK]
                for s in range(ctx_order - 1, -1, -1)
            )
        return " ".join(self.id_to_sym[t] for t in ctx_key)


def verify_arpa_prob_sums(
    arpa_path: Path,
    vocab_size: int,
    max_contexts: int = 2000,
    tol: float = 0.01,
    seed: int = 42,
) -> dict:
    """Verify header counts, finiteness, <s>, unigrams, and exact backoff prob sums across all orders."""
    t0 = time.perf_counter()
    lm = CompactArpaLM.load(arpa_path)

    if lm.header_counts != lm.parsed_counts:
        raise ValueError(f"ARPA header count mismatch: header={lm.header_counts} parsed={lm.parsed_counts}")
    if lm.non_finite_count > 0:
        raise ValueError(f"ARPA contains {lm.non_finite_count} NaN/inf values!")
    if lm.bad_range_count > 0:
        raise ValueError(f"ARPA contains {lm.bad_range_count} probabilities outside [0, 1]!")

    seen_non_special = len(lm.uni_prob) - (1 if lm.eos_id in lm.uni_prob else 0)
    if vocab_size < seen_non_special:
        raise ValueError(f"ARPA has {seen_non_special} non-special unigrams > vocab_size={vocab_size}")

    uni_err = abs(lm.uni_sum - 1.0)
    if uni_err >= tol:
        raise ValueError(f"Unigram probability sum {lm.uni_sum:.6f} deviates from 1.0 by {uni_err:.6f} >= {tol}")

    bos_children = lm._children_of(2, lm.bos_id if lm.use_uint64 else (lm.bos_id,)) if lm.max_order >= 2 else []
    bos_sum = lm.prob_sum_for_context(1, lm.bos_id if lm.use_uint64 else (lm.bos_id,), bos_children)
    if not math.isfinite(bos_sum) or abs(bos_sum - 1.0) >= tol:
        raise ValueError(f"BOS <s> probability sum {bos_sum:.6f} fails check (tol={tol})")

    rng = random.Random(seed)
    per_order_budget = max(1, max_contexts // max(1, lm.max_order - 1))
    checked_per_order: dict[int, int] = {1: 2}  # unigram + <s>
    bo_gt1_checked = 0
    bo_gt1_max_err = 0.0
    max_abs_err = max(uni_err, abs(bos_sum - 1.0))
    worst_order = 1
    worst_ctx = "<unigram>" if uni_err >= abs(bos_sum - 1.0) else "<s>"
    worst_sum = lm.uni_sum if uni_err >= abs(bos_sum - 1.0) else bos_sum

    for child_order in range(2, lm.max_order + 1):
        ctx_order = child_order - 1
        # Collect contexts with children + group sizes for stratified sampling (largest, smallest, bo>1, random).
        if lm.use_uint64:
            arr = lm.codes[child_order]
            if arr.size == 0:
                checked_per_order[child_order] = 0
                continue
            hs = arr >> COMPACT_SHIFT
            is_new = np.empty(hs.size, dtype=bool)
            is_new[0] = True
            is_new[1:] = hs[1:] != hs[:-1]
            starts = np.flatnonzero(is_new)
            lens = np.diff(np.append(starts, hs.size))
            uniq_hs = hs[starts]
            if uniq_hs.size <= per_order_budget:
                chosen_idx = list(range(uniq_hs.size))
            else:
                # Top-20% highest-count, bottom-20% singletons/pruned, up to 20% bo > 1.0, rest random.
                k_top = max(1, per_order_budget // 5)
                k_bot = max(1, per_order_budget // 5)
                k_gt1 = max(1, per_order_budget // 5)
                order_by_len = np.argsort(lens)
                top_idx = order_by_len[-k_top:].tolist()
                bot_idx = order_by_len[:k_bot].tolist()
                gt1_candidates: list[int] = []
                if ctx_order == 1:
                    for gi, hk in enumerate(uniq_hs.tolist()):
                        if lm.backoff_for_context(1, hk) > 1.0:
                            gt1_candidates.append(gi)
                elif lm.codes[ctx_order].size > 0:
                    c_arr = lm.codes[ctx_order]
                    c_pos = np.searchsorted(c_arr, uniq_hs)
                    c_clip = np.minimum(c_pos, c_arr.size - 1)
                    c_hit = (c_pos < c_arr.size) & (c_arr[c_clip] == uniq_hs)
                    c_bo = np.where(c_hit, lm.backoffs[ctx_order][c_clip], 1.0)
                    gt1_candidates = np.flatnonzero(c_bo > 1.0).tolist()
                gt1_pick = gt1_candidates if len(gt1_candidates) <= k_gt1 else rng.sample(gt1_candidates, k_gt1)
                chosen_set = set(top_idx) | set(bot_idx) | set(gt1_pick)
                remaining = [i for i in range(uniq_hs.size) if i not in chosen_set]
                k_rand = min(max(0, per_order_budget - len(chosen_set)), len(remaining))
                chosen_idx = sorted(chosen_set | set(rng.sample(remaining, k_rand)))

            probs_arr = lm.probs[child_order]
            for gi in chosen_idx:
                ctx_key = int(uniq_hs[gi])
                ctx_bo = lm.backoff_for_context(ctx_order, ctx_key)
                s_idx, e_idx = int(starts[gi]), int(starts[gi] + lens[gi])
                children = [(int(arr[j]) & COMPACT_MASK, float(probs_arr[j])) for j in range(s_idx, e_idx)]
                ps = lm.prob_sum_for_context(ctx_order, ctx_key, children)
                if not math.isfinite(ps):
                    raise ValueError(
                        f"Non-finite prob sum at order={child_order} ctx={lm.format_context(ctx_order, ctx_key)!r}"
                    )
                err = abs(ps - 1.0)
                if math.isfinite(ctx_bo) and ctx_bo > 1.0:
                    bo_gt1_checked += 1
                    bo_gt1_max_err = max(bo_gt1_max_err, err)
                if err > max_abs_err:
                    max_abs_err, worst_order, worst_sum = err, child_order, ps
                    worst_ctx = lm.format_context(ctx_order, ctx_key)
                if err >= tol:
                    raise ValueError(
                        f"ARPA prob_sum failed at order={child_order} ctx={lm.format_context(ctx_order, ctx_key)!r}: "
                        f"sum={ps:.6f} (err={err:.6f} >= {tol})"
                    )
            checked_per_order[child_order] = len(chosen_idx)
        else:
            groups: dict[tuple[int, ...], list[tuple[int, float]]] = defaultdict(list)
            for k, p in lm.probs[child_order].items():
                groups[k[:-1]].append((k[-1], p))
            items = list(groups.items())
            if len(items) > per_order_budget:
                gt1_items = [it for it in items if lm.backoff_for_context(ctx_order, it[0]) > 1.0]
                other_items = [it for it in items if lm.backoff_for_context(ctx_order, it[0]) <= 1.0]
                k_gt1 = min(len(gt1_items), max(1, per_order_budget // 5))
                pick = rng.sample(gt1_items, k_gt1)
                k_rem = max(0, per_order_budget - len(pick))
                pick.extend(rng.sample(other_items, min(k_rem, len(other_items))))
                items = pick
            for ctx_key, children in items:
                ctx_bo = lm.backoff_for_context(ctx_order, ctx_key)
                ps = lm.prob_sum_for_context(ctx_order, ctx_key, children)
                if not math.isfinite(ps) or abs(ps - 1.0) >= tol:
                    raise ValueError(
                        f"ARPA prob_sum failed at order={child_order} ctx={lm.format_context(ctx_order, ctx_key)!r}: "
                        f"sum={ps:.6f} (tol={tol})"
                    )
                err = abs(ps - 1.0)
                if math.isfinite(ctx_bo) and ctx_bo > 1.0:
                    bo_gt1_checked += 1
                    bo_gt1_max_err = max(bo_gt1_max_err, err)
                if err > max_abs_err:
                    max_abs_err, worst_order, worst_sum = err, child_order, ps
                    worst_ctx = lm.format_context(ctx_order, ctx_key)
            checked_per_order[child_order] = len(items)

    if lm.missing_backoffs > 0:
        raise ValueError(f"ARPA is missing {lm.missing_backoffs} required backoff weights on backed-off contexts!")

    report = {
        "passed": True,
        "max_order": lm.max_order,
        "header_counts": lm.header_counts,
        "unigram_sum": round(lm.uni_sum, 8),
        "bos_sum": round(bos_sum, 8),
        "seen_non_special_unigrams": seen_non_special,
        "missing_vocab_unigrams": vocab_size - seen_non_special,
        "checked_per_order": checked_per_order,
        "bo_gt1_checked": bo_gt1_checked,
        "bo_gt1_max_err": round(bo_gt1_max_err, 8),
        "max_abs_err": round(max_abs_err, 8),
        "worst_order": worst_order,
        "worst_sum": round(worst_sum, 8),
        "worst_ctx": worst_ctx,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"---- ARPA PROB-SUM VERIFY PASSED ({report['elapsed_s']}s) ----\n"
        f"  unigram_sum={lm.uni_sum:.6f} | bos_sum={bos_sum:.6f} | missing_unigrams={vocab_size - seen_non_special}\n"
        f"  checked_per_order={checked_per_order} | bo_gt1_checked={bo_gt1_checked} (max_err={bo_gt1_max_err:.6f})\n"
        f"  max_abs_err={max_abs_err:.6f} (worst_order={worst_order}, sum={worst_sum:.6f}, tol={tol})",
        flush=True,
    )
    return report


def verify_pure_gujarati_unigrams(
    arpa_path: Path,
    tokenizer: spm.SentencePieceProcessor,
    token_offset: int = DEFAULT_TOKEN_OFFSET,
) -> list[str]:
    """Assert every non-special ARPA unigram piece contains only ▁ or non-digit Gujarati chars."""
    offenders: list[tuple[str, int, str]] = []
    seen_unigrams: list[str] = []
    in_uni = False
    with arpa_path.open(encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            if s == "\\1-grams:":
                in_uni = True
                continue
            if in_uni and s.startswith("\\"):
                break
            if not in_uni:
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            sym = parts[1]
            if sym in ("<unk>", "<s>", "</s>"):
                continue
            tok_id = ord(sym) - token_offset
            if tok_id < 0 or tok_id >= tokenizer.get_piece_size():
                offenders.append((sym, tok_id, "<out_of_range>"))
                continue
            piece = tokenizer.id_to_piece(tok_id)
            seen_unigrams.append(piece)
            for ch in piece:
                cp = ord(ch)
                is_space_marker = ch == "\u2581"
                is_guj_non_digit = (0x0A80 <= cp <= 0x0AFF) and not (0x0AE6 <= cp <= 0x0AEF)
                if not (is_space_marker or is_guj_non_digit):
                    offenders.append((sym, tok_id, piece))
                    break
    if offenders:
        raise ValueError(f"Non-Gujarati unigrams found in {arpa_path}: {offenders}")
    print(f"---- PURE-GUJARATI UNIGRAM CHECK PASSED ({len(seen_unigrams)} non-special pieces, 0 non-Gujarati) ----", flush=True)
    return seen_unigrams


def _query_arpa_sent_nll(lm: CompactArpaLM, ids: list[int]) -> float:
    """Negative log2 likelihood of [BOS] + ids + [EOS] under CompactArpaLM."""
    seq = [lm.bos_id] + ids + [lm.eos_id]
    nll = 0.0
    for i in range(1, len(seq)):
        lo = max(0, i - lm.max_order + 1)
        win = seq[lo : i + 1]
        ord_k = len(win)
        if lm.use_uint64:
            code = 0
            for tid in win:
                code = (code << COMPACT_SHIFT) | tid
            p = lm.prob_code(ord_k, code)
        else:
            p = lm.prob_code(ord_k, tuple(win))
        nll -= math.log2(max(p, 1e-12))
    return nll


def eval_dev_perplexity(
    lm_or_path: CompactArpaLM | Path,
    dev_manifests: list[Path],
    tokenizer: spm.SentencePieceProcessor,
    token_offset: int = DEFAULT_TOKEN_OFFSET,
) -> dict[str, dict[str, float]]:
    """Compute exact BPE token perplexity (incl. </s>) on dev manifests on CPU."""
    lm = CompactArpaLM.load(lm_or_path) if isinstance(lm_or_path, Path) else lm_or_path
    results: dict[str, dict[str, float]] = {}
    for path in dev_manifests:
        total_nll = 0.0
        total_toks = 0
        total_sents = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                text = clean_text(json.loads(line)["text"])
                if not text:
                    continue
                sp_ids = tokenizer.encode(text)
                if not sp_ids:
                    continue
                lm_ids = []
                for tid in sp_ids:
                    if tid == 0:
                        lm_ids.append(lm.unk_id)
                    else:
                        sym = token_to_arpa_sym(tid, token_offset)
                        lm_ids.append(lm.sym_to_id.get(sym, lm.unk_id))
                total_nll += _query_arpa_sent_nll(lm, lm_ids)
                total_toks += len(lm_ids) + 1  # + </s>
                total_sents += 1
        bpc = total_nll / max(total_toks, 1)
        results[path.name] = {"sents": total_sents, "toks": total_toks, "bits_per_tok": bpc, "ppl": 2.0 ** bpc}
    return results


def mix_arpa_models(
    arpa_in: Path,
    arpa_ext: Path,
    in_domain_mix: float,
    out_arpa: Path,
    max_order: int | None = None,
) -> dict[int, int]:
    """Linearly interpolate two ARPA LMs: P_mix(w|h) = lam * P_in(w|h) + (1 - lam) * P_ext(w|h)."""
    assert 0.0 < in_domain_mix < 1.0, "in_domain_mix must be strictly in (0, 1)"
    t_start = time.perf_counter()
    print(
        f"---- MIXING ARPA (in={arpa_in.name}, ext={arpa_ext.name}, lambda_in={in_domain_mix:.3f}) ----",
        flush=True,
    )
    lm_a = CompactArpaLM.load(arpa_in)
    lm_b = CompactArpaLM.load(arpa_ext)
    if max_order is None:
        max_order = max(lm_a.max_order, lm_b.max_order)
    assert lm_a.use_uint64 and lm_b.use_uint64, "Fast ARPA mixer expects compact (<=255 syms, <=8 order) ARPAs"

    # Build unified symbol table (sorted so ARPA output order stays clean).
    all_syms = sorted(set(lm_a.id_to_sym[1:]) | set(lm_b.id_to_sym[1:]))
    assert len(all_syms) <= 255, f"Union vocab has {len(all_syms)} syms (>255)!"
    sym_to_u = {s: i + 1 for i, s in enumerate(all_syms)}
    u_to_sym = [""] + all_syms
    bos_u = sym_to_u["<s>"]
    eos_u = sym_to_u["</s>"]
    unk_u = sym_to_u["<unk>"]

    map_a = np.zeros(len(lm_a.id_to_sym), dtype=np.uint8)
    for i, s in enumerate(lm_a.id_to_sym[1:], start=1):
        map_a[i] = sym_to_u[s]
    map_b = np.zeros(len(lm_b.id_to_sym), dtype=np.uint8)
    for i, s in enumerate(lm_b.id_to_sym[1:], start=1):
        map_b[i] = sym_to_u[s]

    def remap_codes(codes: np.ndarray, sym_map: np.ndarray, order: int) -> np.ndarray:
        if codes.size == 0:
            return codes
        out = np.zeros_like(codes)
        for j in range(order - 1, -1, -1):
            sh = COMPACT_SHIFT * j
            out |= sym_map[(codes >> sh) & COMPACT_MASK].astype(np.uint64) << sh
        return out

    def query_model_batch(lm: CompactArpaLM, u_codes: np.ndarray, rev_map: np.ndarray, order: int) -> np.ndarray:
        if u_codes.size == 0:
            return np.empty(0, dtype=np.float64)
        # If target token w is absent from this component's vocabulary (e.g. w in V_b \ V_a),
        # its component probability MUST be 0.0 (matching order=1) so we don't double-count unk_prob!
        target_in_lm = rev_map[u_codes & COMPACT_MASK] != 0
        out = np.zeros(u_codes.size, dtype=np.float64)
        valid_idx = np.flatnonzero(target_in_lm)
        if valid_idx.size == 0:
            return out

        u_valid = u_codes[valid_idx]
        rev_unk = rev_map.copy()
        rev_unk[rev_unk == 0] = lm.unk_id
        local_codes = np.zeros_like(u_valid)
        for j in range(order - 1, -1, -1):
            sh = COMPACT_SHIFT * j
            local_codes |= rev_unk[(u_valid >> sh) & COMPACT_MASK].astype(np.uint64) << sh

        # Vectorized iterative backoff (handles 7M+ 8-grams in seconds!).
        bo_acc = np.ones(u_valid.size, dtype=np.float64)
        active = np.arange(u_valid.size)
        cur_codes = local_codes
        vals = np.zeros(u_valid.size, dtype=np.float64)
        for cur_ord in range(order, 1, -1):
            if active.size == 0:
                break
            if cur_ord <= lm.max_order and lm.codes[cur_ord].size > 0:
                arr = lm.codes[cur_ord]
                pos = np.searchsorted(arr, cur_codes)
                clipped = np.minimum(pos, arr.size - 1)
                hit = (pos < arr.size) & (arr[clipped] == cur_codes)
                if np.any(hit):
                    vals[active[hit]] = bo_acc[hit] * lm.probs[cur_ord][clipped[hit]]
                miss = ~hit
            else:
                miss = np.ones(active.size, dtype=bool)
            if not np.any(miss):
                active = active[:0]
                break
            active = active[miss]
            bo_acc = bo_acc[miss]
            cur_codes = cur_codes[miss]

            # Multiply accumulated backoff weight by alpha(h) at order cur_ord - 1.
            h_codes = cur_codes >> COMPACT_SHIFT
            ctx_ord = cur_ord - 1
            if ctx_ord == 1:
                bo_lut = np.ones(len(lm.id_to_sym), dtype=np.float64)
                for tid, bval in lm.uni_bo.items():
                    bo_lut[tid] = bval
                bo_lut[lm.bos_id] = lm.bos_bo
                bo_acc *= bo_lut[h_codes]
            elif ctx_ord <= lm.max_order and lm.codes[ctx_ord].size > 0:
                c_arr = lm.codes[ctx_ord]
                c_pos = np.searchsorted(c_arr, h_codes)
                c_clip = np.minimum(c_pos, c_arr.size - 1)
                c_hit = (c_pos < c_arr.size) & (c_arr[c_clip] == h_codes)
                step_bo = np.where(c_hit, lm.backoffs[ctx_ord][c_clip], 1.0)
                step_bo = np.where(np.isnan(step_bo), 1.0, step_bo)
                bo_acc *= step_bo
            suffix_mask = np.uint64((1 << (COMPACT_SHIFT * (cur_ord - 1))) - 1)
            cur_codes = cur_codes & suffix_mask

        if active.size > 0:
            uni_lut = np.full(len(lm.id_to_sym), lm.unk_prob, dtype=np.float64)
            for tid, pval in lm.uni_prob.items():
                uni_lut[tid] = pval
            vals[active] = bo_acc * uni_lut[cur_codes]
        out[valid_idx] = vals
        return out

    rev_a = np.zeros(len(u_to_sym), dtype=np.uint8)
    for i, s in enumerate(lm_a.id_to_sym[1:], start=1):
        rev_a[sym_to_u[s]] = i
    rev_b = np.zeros(len(u_to_sym), dtype=np.uint8)
    for i, s in enumerate(lm_b.id_to_sym[1:], start=1):
        rev_b[sym_to_u[s]] = i

    lam = float(in_domain_mix)
    lam_b = 1.0 - lam

    # Order 1: union of non-special unigrams + </s> + <s> + <unk>
    uni_syms = [s for s in all_syms if s not in ("<unk>", "<s>")]
    uni_u = np.array(sorted(sym_to_u[s] for s in uni_syms), dtype=np.uint64)
    uni_p = np.empty(uni_u.size, dtype=np.float64)
    for i, uid in enumerate(uni_u.tolist()):
        pa = lm_a.uni_prob.get(int(rev_a[uid]), 0.0) if rev_a[uid] else 0.0
        pb = lm_b.uni_prob.get(int(rev_b[uid]), 0.0) if rev_b[uid] else 0.0
        uni_p[i] = lam * pa + lam_b * pb
    unk_p = lam * lm_a.unk_prob + lam_b * lm_b.unk_prob

    with tempfile.TemporaryDirectory(prefix="guj_mix_") as tmp_str:
        tmp_dir = Path(tmp_str)
        np.save(tmp_dir / "mix_1_c.npy", uni_u)
        np.save(tmp_dir / "mix_1_p.npy", uni_p)

        prev_c = uni_u
        prev_p = uni_p
        bos_bo = 1.0

        for order in range(2, max_order + 1):
            t0 = time.perf_counter()
            ca = remap_codes(lm_a.codes[order], map_a, order) if order <= lm_a.max_order else np.empty(0, dtype=np.uint64)
            cb = remap_codes(lm_b.codes[order], map_b, order) if order <= lm_b.max_order else np.empty(0, dtype=np.uint64)
            ca.sort()
            cb.sort()
            union_c = np.union1d(ca, cb)
            if union_c.size == 0:
                del ca, cb
                np.save(tmp_dir / f"bo_{order - 1}.npy", np.ones(prev_c.size, dtype=np.float64))
                np.save(tmp_dir / f"mix_{order}_c.npy", union_c)
                np.save(tmp_dir / f"mix_{order}_p.npy", np.empty(0, dtype=np.float64))
                prev_c = union_c
                prev_p = np.empty(0, dtype=np.float64)
                print(f"  mixed order={order}:          0 union n-grams ({time.perf_counter()-t0:.1f}s)", flush=True)
                continue

            # Query exact probs on union: reuse exact values where present in A/B, backoff otherwise!
            pa_arr = query_model_batch(lm_a, union_c, rev_a, order)
            pb_arr = query_model_batch(lm_b, union_c, rev_b, order)
            pmix = lam * pa_arr + lam_b * pb_arr
            del pa_arr, pb_arr, ca, cb

            # Exact renormalized backoff weights for every context in order - 1
            h = union_c >> COMPACT_SHIFT
            is_new = np.empty(h.size, dtype=bool)
            is_new[0] = True
            is_new[1:] = h[1:] != h[:-1]
            grp_starts = np.flatnonzero(is_new)
            grp_h = h[grp_starts]
            del h, is_new

            suffix_mask = np.uint64((1 << (COMPACT_SHIFT * (order - 1))) - 1)
            p_low = _sorted_lookup(prev_c, prev_p, union_c & suffix_mask, unk_p)
            sum_high = np.add.reduceat(pmix, grp_starts)
            sum_low = np.add.reduceat(p_low, grp_starts)
            has_kept = np.ones(grp_starts.size, dtype=bool)
            del p_low, grp_starts

            bo_vals = _compute_backoff_weights(sum_high, sum_low, has_kept, 1e-10)
            prev_bo = _sorted_lookup(grp_h, bo_vals, prev_c, 1.0)
            np.save(tmp_dir / f"bo_{order - 1}.npy", prev_bo)
            if order == 2:
                bos_pos = np.searchsorted(grp_h, np.uint64(bos_u))
                if bos_pos < grp_h.size and int(grp_h[bos_pos]) == bos_u:
                    bos_bo = float(bo_vals[bos_pos])

            np.save(tmp_dir / f"mix_{order}_c.npy", union_c)
            np.save(tmp_dir / f"mix_{order}_p.npy", pmix)
            prev_c, prev_p = union_c, pmix
            print(f"  mixed order={order}: {union_c.size:10,} union n-grams ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Free input LMs before writing
        del lm_a, lm_b

        order_counts = {1: int(uni_u.size) + 2}
        for order in range(2, max_order + 1):
            order_counts[order] = int(np.load(tmp_dir / f"mix_{order}_c.npy", mmap_mode="r").shape[0])

        out_arpa.parent.mkdir(parents=True, exist_ok=True)
        with out_arpa.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as handle:
            handle.write("\\data\\\n")
            for order in range(1, max_order + 1):
                handle.write(f"ngram {order}={order_counts[order]}\n")
            handle.write("\n\\1-grams:\n")
            handle.write(f"{safe_log10(unk_p):.6f}\t<unk>\t0.000000\n")
            handle.write(f"-99.000000\t<s>\t{safe_log10(bos_bo):.6f}\n")
            bo_1 = np.load(tmp_dir / "bo_1.npy")
            eos_idx = np.flatnonzero(uni_u == eos_u)
            if eos_idx.size > 0:
                handle.write(f"{safe_log10(float(uni_p[eos_idx[0]])):.6f}\t</s>\n")
            for i in range(uni_u.size):
                uid = int(uni_u[i])
                if uid == eos_u:
                    continue
                handle.write(f"{safe_log10(float(uni_p[i])):.6f}\t{u_to_sym[uid]}\t{safe_log10(float(bo_1[i])):.6f}\n")

            for order in range(2, max_order + 1):
                handle.write(f"\n\\{order}-grams:\n")
                k_c = np.load(tmp_dir / f"mix_{order}_c.npy").tolist()
                k_p = np.load(tmp_dir / f"mix_{order}_p.npy").tolist()
                k_bo = np.load(tmp_dir / f"bo_{order}.npy").tolist() if order < max_order else None
                shifts = [COMPACT_SHIFT * s for s in range(order - 1, -1, -1)]
                lines_buf: list[str] = []
                for idx, code in enumerate(k_c):
                    syms = " ".join(u_to_sym[(code >> sh) & COMPACT_MASK] for sh in shifts)
                    lp = math.log10(max(k_p[idx], 1e-12))
                    if k_bo is not None and (code & COMPACT_MASK) != eos_u:
                        lines_buf.append(f"{lp:.6f}\t{syms}\t{math.log10(max(k_bo[idx], 1e-12)):.6f}\n")
                    else:
                        lines_buf.append(f"{lp:.6f}\t{syms}\n")
                    if len(lines_buf) >= 100_000:
                        handle.writelines(lines_buf)
                        lines_buf.clear()
                if lines_buf:
                    handle.writelines(lines_buf)
            handle.write("\n\\end\\\n")

    print(f"Mixed ARPA written to {out_arpa} in {time.perf_counter()-t_start:.1f}s | Counts: {order_counts}", flush=True)
    return order_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Modified Kneser-Ney BPE ARPA LM for NeMo NGPU-LM",
        epilog=(
            "Reproduce guj_bpe8_mega: "
            "python scripts/build_bpe_lm.py "
            "--train-manifest data/full_manifest/manifests/train_fleurs_clean.jsonl "
            "data/full_manifest/manifests/train_kathbath_clean.jsonl "
            "data/full_manifest/manifests/train_indicvoices_clean.jsonl "
            "data/full_manifest/manifests/train_shrutilipi.jsonl.tmp "
            "--text-file data/lm/external_text/guj_ext_clean.txt "
            "--order 8 --min-counts 1 1 1 2 2 2 2 2 "
            "--ext-min-counts 1 1 2 4 6 7 8 8 "
            "--in-domain-mix 0.50 --mix-mode pooled "
            "--out-arpa data/lm/guj_bpe8_mega.arpa --out-nemo data/lm/guj_bpe8_mega.nemo"
        ),
    )
    parser.add_argument("--nemo-model", type=Path, default=Path("runs/run3_clean_top8/best.nemo"))
    parser.add_argument(
        "--train-manifest",
        nargs="*",
        type=Path,
        default=[
            Path("data/full_manifest/manifests/train_fleurs_clean.jsonl"),
            Path("data/full_manifest/manifests/train_kathbath_clean.jsonl"),
            Path("data/full_manifest/manifests/train_indicvoices_clean.jsonl"),
        ],
    )
    parser.add_argument(
        "--text-file",
        nargs="+",
        type=Path,
        default=[],
        help="Optional plain UTF-8 one-sentence-per-line external Gujarati text files",
    )
    parser.add_argument("--max-external-lines", type=int, default=None, help="Optional cap on lines read from --text-file")
    parser.add_argument("--firewall", type=Path, default=Path("data/eval_firewall.json"))
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument(
        "--min-counts",
        nargs="+",
        type=int,
        default=None,
        help="Non-decreasing raw min_count per order (default: [1,1,1,2,...,2])",
    )
    parser.add_argument(
        "--ext-min-counts",
        nargs="+",
        type=int,
        default=None,
        help="Non-decreasing raw min_count per order for external component when --in-domain-mix is set",
    )
    parser.add_argument(
        "--in-domain-mix",
        type=float,
        default=None,
        help="If set in (0, 1), linearly interpolate in-domain MKN with --mix-mode ('pooled' or 'external')",
    )
    parser.add_argument(
        "--mix-mode",
        choices=["pooled", "external"],
        default="pooled",
        help="Second component for --in-domain-mix: 'pooled' (in-domain+external, default) or 'external' only",
    )
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--out-arpa", type=Path, required=True)
    parser.add_argument("--out-nemo", type=Path, default=None, help="Optional compiled NGPU-LM .nemo cache")
    parser.add_argument("--verify-arpa", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify-max-contexts", type=int, default=2000)
    parser.add_argument(
        "--allow-non-gujarati-unigrams",
        action="store_true",
        help="Skip the post-build pure-Gujarati unigram check (default: strictly enforced)",
    )
    parser.add_argument("--eval-dev", nargs="*", type=Path, default=None, help="Optional dev JSONLs for CPU BPE perplexity")
    args = parser.parse_args()

    if args.min_counts is None:
        min_counts = [1 if order <= 3 else 2 for order in range(1, args.order + 1)]
    else:
        min_counts = args.min_counts

    tokenizer = load_sentencepiece_from_nemo(args.nemo_model)
    vocab_size = tokenizer.get_piece_size()
    print(f"Loaded tokenizer from {args.nemo_model} (vocab_size={vocab_size})", flush=True)

    if args.in_domain_mix is not None:
        if not args.text_file:
            raise ValueError("--in-domain-mix requires at least one --text-file")
        ext_min_counts = args.ext_min_counts if args.ext_min_counts is not None else min_counts
        in_corpus = load_corpus_flat(
            args.train_manifest,
            tokenizer=tokenizer,
            firewall_path=args.firewall,
            dedup=not args.no_dedup,
            label="IN-DOMAIN",
        )
        if args.mix_mode == "pooled":
            other_corpus = load_corpus_flat(
                args.train_manifest,
                tokenizer=tokenizer,
                firewall_path=args.firewall,
                text_files=args.text_file,
                dedup=not args.no_dedup,
                max_external_lines=args.max_external_lines,
                label="POOLED",
            )
        else:
            seen_hashes: set[bytes] = set()
            # Preload hashes from in-domain so external-only component has disjoint sentences.
            load_corpus_flat(
                args.train_manifest,
                tokenizer=tokenizer,
                firewall_path=args.firewall,
                dedup=not args.no_dedup,
                seen_hashes=seen_hashes,
                label="IN-DOMAIN-HASHES",
            )
            other_corpus = load_corpus_flat(
                [],
                tokenizer=tokenizer,
                firewall_path=args.firewall,
                text_files=args.text_file,
                dedup=not args.no_dedup,
                max_external_lines=args.max_external_lines,
                seen_hashes=seen_hashes,
                label="EXTERNAL",
            )
        with tempfile.TemporaryDirectory(prefix="guj_mix_src_") as tmp_str:
            tmp_dir = Path(tmp_str)
            in_arpa = tmp_dir / "in_domain.arpa"
            other_arpa = tmp_dir / f"{args.mix_mode}.arpa"
            build_mkn_arpa(in_corpus, args.order, min_counts, in_arpa)
            del in_corpus
            build_mkn_arpa(other_corpus, args.order, ext_min_counts, other_arpa)
            del other_corpus
            mix_arpa_models(in_arpa, other_arpa, args.in_domain_mix, args.out_arpa, max_order=args.order)
    else:
        corpus = load_corpus_flat(
            args.train_manifest,
            tokenizer=tokenizer,
            firewall_path=args.firewall,
            text_files=args.text_file,
            dedup=not args.no_dedup,
            max_external_lines=args.max_external_lines,
            label="POOLED",
        )
        build_mkn_arpa(corpus, max_order=args.order, min_counts=min_counts, out_arpa=args.out_arpa)
        del corpus

    if args.verify_arpa:
        verify_arpa_prob_sums(args.out_arpa, vocab_size=vocab_size, max_contexts=args.verify_max_contexts)

    if not args.allow_non_gujarati_unigrams:
        verify_pure_gujarati_unigrams(args.out_arpa, tokenizer=tokenizer)

    if args.eval_dev:
        ppls = eval_dev_perplexity(args.out_arpa, args.eval_dev, tokenizer)
        print("---- CPU DEV BPE PERPLEXITY ----", flush=True)
        for name, metrics in ppls.items():
            print(f"  {name:28s}: sents={metrics['sents']:4d} toks={metrics['toks']:6d} ppl={metrics['ppl']:.4f}", flush=True)

    if args.out_nemo is not None:
        from nemo.collections.asr.parts.submodules.ngram_lm import NGramGPULanguageModel

        print(f"Compiling ARPA into NGPU-LM ({args.out_nemo}) ...", flush=True)
        t0 = time.perf_counter()
        lm = NGramGPULanguageModel.from_arpa(
            lm_path=args.out_arpa,
            vocab_size=vocab_size,
            normalize_unk=True,
            use_triton=True,
        )
        args.out_nemo.parent.mkdir(parents=True, exist_ok=True)
        lm.save_to(str(args.out_nemo))
        print(f"Saved compiled NGPU-LM to {args.out_nemo} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
