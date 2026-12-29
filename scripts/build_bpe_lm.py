from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import tarfile
import time

import sentencepiece as spm

from guj_asr.diagnostics import detect_scripts
from guj_asr.hygiene import clean_text

DEFAULT_TOKEN_OFFSET = 100  # Must match nemo.collections.asr.parts.submodules.ngram_lm.constants
BOS_ID = 5000
EOS_ID = 5001
SHIFT_BITS = 13  # 2^13 = 8192 > 5001
TOK_MASK = (1 << SHIFT_BITS) - 1


def load_sentencepiece_from_nemo(nemo_path: Path) -> spm.SentencePieceProcessor:
    """Extract the embedded tokenizer.model from a .nemo tar archive."""
    with tarfile.open(nemo_path, "r") as archive:
        for member in archive.getmembers():
            if member.name.endswith(".model"):
                raw_bytes = archive.extractfile(member).read()
                return spm.SentencePieceProcessor(model_proto=raw_bytes)
    raise FileNotFoundError(f"No SentencePiece .model found inside {nemo_path}")


def load_unique_sentences(
    manifest_paths: list[Path],
    tokenizer: spm.SentencePieceProcessor,
    firewall_path: Path | None,
    dedup: bool = True,
) -> list[list[int]]:
    """Read manifests, clean text, guard against firewall leaks & non-Gujarati script, and tokenize."""
    blocked_ge3: set[str] = set()
    if firewall_path is not None and firewall_path.exists():
        fw_data = json.loads(firewall_path.read_text(encoding="utf-8"))
        blocked_ge3 = set(fw_data.get("blocked_texts_ge3", []))

    seen_texts: set[str] = set()
    sentences: list[list[int]] = []
    skipped_fw = 0
    skipped_script = 0
    skipped_unk = 0
    skipped_dup = 0

    for path in manifest_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = clean_text(row["text"])
                if not text:
                    continue
                if text in blocked_ge3:
                    skipped_fw += 1
                    continue
                if detect_scripts(text):
                    skipped_script += 1
                    continue
                if dedup:
                    if text in seen_texts:
                        skipped_dup += 1
                        continue
                    seen_texts.add(text)
                ids = tokenizer.encode(text)
                if not ids:
                    continue
                if 0 in ids:
                    skipped_unk += 1
                    continue
                sentences.append([BOS_ID] + ids + [EOS_ID])

    print(
        f"Loaded {len(sentences):,} sentences "
        f"(skipped: dup={skipped_dup:,}, fw={skipped_fw}, script={skipped_script}, unk={skipped_unk})",
        flush=True,
    )
    return sentences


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


def token_to_arpa_sym(tok_id: int, token_offset: int) -> str:
    if tok_id == BOS_ID:
        return "<s>"
    if tok_id == EOS_ID:
        return "</s>"
    return chr(tok_id + token_offset)


def compute_discounts(counts: dict[int, int]) -> tuple[float, float, float]:
    """Chen & Goodman (1998) Modified Kneser-Ney discounts (D1, D2, D3+)."""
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


def build_mkn_arpa(
    sentences: list[list[int]],
    max_order: int,
    min_counts: list[int],
    out_arpa: Path,
    unk_mass: float = 1e-6,
    token_offset: int = DEFAULT_TOKEN_OFFSET,
) -> dict[int, int]:
    """Build a pruned Interpolated Modified Kneser-Ney ARPA file compatible with NeMo NGPU-LM."""
    assert len(min_counts) == max_order
    # Monotone min_counts guarantee prefix & suffix closure for every surviving n-gram.
    for idx in range(1, max_order):
        assert min_counts[idx] >= min_counts[idx - 1], "min_counts must be non-decreasing!"

    t_start = time.perf_counter()
    print(f"---- BUILDING MKN {max_order}-GRAM ARPA (min_counts={min_counts}) ----", flush=True)

    # Step 1: Collect raw counts & compute continuation counts bottom-up via top-down unique left contexts.
    # To keep RAM modest, we store raw counts only for n=1..max_order where needed (<= ~10M ints total for 6-gram).
    raw_counts: dict[int, dict[int, int]] = {}
    for order in range(1, max_order + 1):
        t0 = time.perf_counter()
        raw_counts[order] = count_raw_for_order(sentences, order)
        print(f"  counted raw order={order}: {len(raw_counts[order]):9,} unique ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Step 2: Compute Kneser-Ney effective counts (top order uses raw; lower orders use unique left contexts,
    # except BOS-initial n-grams which cannot have a left context and therefore use raw counts).
    kn_counts: dict[int, dict[int, int]] = {}
    kn_counts[max_order] = raw_counts[max_order]

    for order in range(max_order - 1, 0, -1):
        t0 = time.perf_counter()
        suffix_mask = (1 << (SHIFT_BITS * order)) - 1
        bos_shift = SHIFT_BITS * (order - 1)
        cont: dict[int, int] = defaultdict(int)
        for higher_code in raw_counts[order + 1]:
            suffix_code = higher_code & suffix_mask
            cont[suffix_code] += 1
        # Override BOS-initial n-grams with raw counts (no left context exists before <s>).
        for code, raw_c in raw_counts[order].items():
            if (code >> bos_shift) == BOS_ID:
                cont[code] = raw_c
        # Guarantee every raw n-gram key exists (e.g. if an utterance had length == order)
        kn_counts[order] = dict(cont)
        print(
            f"  computed KN order={order}: {len(kn_counts[order]):9,} entries ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Step 3: Base unigram probabilities (excluding <s>, which is never predicted as a target).
    uni_kn = kn_counts[1]
    denom_uni = sum(c for tok, c in uni_kn.items() if tok != BOS_ID)
    assert denom_uni > 0, "Empty unigram continuation counts!"

    probs: dict[int, dict[int, float]] = {}
    probs[1] = {}
    for tok, c in uni_kn.items():
        if tok == BOS_ID:
            continue
        probs[1][tok] = (1.0 - unk_mass) * (c / denom_uni)

    # Sanity: unigram sum + unk_mass == 1.0
    uni_sum = sum(probs[1].values()) + unk_mass
    print(f"  unigrams={len(probs[1])} (+<s> +<unk>) | sum={uni_sum:.8f}", flush=True)

    # Step 4: Interpolated Modified Kneser-Ney probabilities for orders 2..max_order
    # using FULL unpruned counts for accuracy, then emitting only raw_count >= min_counts[order-1].
    kept_probs: dict[int, dict[int, float]] = {}
    kept_probs[1] = dict(probs[1])

    # Pre-sort/group per order into context -> list of (word, kn_count)
    # Also compute exact pruned backoff weights alpha(h) for orders 1..max_order-1.
    backoffs: dict[int, dict[int, float]] = {order: {} for order in range(1, max_order)}

    for order in range(2, max_order + 1):
        t0 = time.perf_counter()
        cur_kn = kn_counts[order]
        cur_raw = raw_counts[order]
        prev_probs = probs[order - 1]
        min_c = min_counts[order - 1]
        d1, d2, d3 = compute_discounts(cur_kn)
        print(f"  order={order}: discounts D=({d1:.4f}, {d2:.4f}, {d3:.4f}), prune min_raw={min_c}", flush=True)

        # Group full KN counts by prefix h = code >> SHIFT_BITS
        ctx_items: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for code, c in cur_kn.items():
            h = code >> SHIFT_BITS
            w = code & TOK_MASK
            if w == BOS_ID:
                continue
            ctx_items[h].append((w, c))

        cur_probs: dict[int, float] = {}
        cur_kept: dict[int, float] = {}
        prev_order_kept = kept_probs[order - 1]
        prev_suffix_mask = (1 << (SHIFT_BITS * (order - 2))) - 1 if order > 2 else 0

        for h, items in ctx_items.items():
            total_c = 0
            n1 = n2 = n3p = 0
            for _, c in items:
                total_c += c
                if c == 1:
                    n1 += 1
                elif c == 2:
                    n2 += 1
                else:
                    n3p += 1
            if total_c == 0:
                continue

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

            # Renormalize backoff weight so kept arcs + backed-off mass sum to 1.0.
            # Note: h must exist in prev_order_kept (guaranteed by monotone min_counts!).
            if h in prev_order_kept or (order == 2 and h == BOS_ID):
                if not has_kept:
                    backoffs[order - 1][h] = 1.0
                else:
                    rem_high = 1.0 - sum_high_kept
                    rem_low = 1.0 - sum_low_kept
                    if rem_high > 1e-12 and rem_low > 1e-12:
                        backoffs[order - 1][h] = min(max(rem_high / rem_low, 1e-10), 1.0)
                    else:
                        backoffs[order - 1][h] = min(max(gamma, 1e-10), 1.0)

        # Free lower-order full unpruned prob dict once no longer needed
        del probs[order - 1]
        del ctx_items
        if order < max_order:
            probs[order] = cur_probs
        kept_probs[order] = cur_kept
        print(
            f"  order={order}: kept={len(cur_kept):9,} / {len(cur_kn):9,} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Free raw/kn dicts before writing ARPA
    del raw_counts, kn_counts, probs

    # Verify exact prefix & suffix closure on all kept orders >= 2
    for order in range(2, max_order + 1):
        suffix_mask = (1 << (SHIFT_BITS * (order - 1))) - 1
        prev_set = kept_probs[order - 1]
        for code in kept_probs[order]:
            pref = code >> SHIFT_BITS
            if pref not in prev_set and not (order == 2 and pref == BOS_ID):
                raise AssertionError(f"Prefix closure violation at order {order}: {decode_ngram(code, order)}")
            w = code & TOK_MASK
            if w != EOS_ID:
                suff = code & suffix_mask
                if suff not in prev_set:
                    raise AssertionError(f"Suffix closure violation at order {order}: {decode_ngram(code, order)}")

    # Step 5: Write standard ARPA file (base-10 log probabilities)
    out_arpa.parent.mkdir(parents=True, exist_ok=True)
    order_counts: dict[int, int] = {
        1: len(kept_probs[1]) + 2,  # + <unk> and <s>
    }
    for order in range(2, max_order + 1):
        order_counts[order] = len(kept_probs[order])

    print(f"Writing ARPA to {out_arpa} ...", flush=True)
    with out_arpa.open("w", encoding="utf-8") as handle:
        handle.write("\\data\\\n")
        for order in range(1, max_order + 1):
            handle.write(f"ngram {order}={order_counts[order]}\n")

        # 1-grams: <unk>, <s>, </s>, then vocab tokens sorted by id
        handle.write("\n\\1-grams:\n")
        handle.write(f"{safe_log10(unk_mass):.6f}\t<unk>\t0.000000\n")
        bos_bo = backoffs[1].get(BOS_ID, 1.0)
        handle.write(f"-99.000000\t<s>\t{safe_log10(bos_bo):.6f}\n")
        if EOS_ID in kept_probs[1]:
            handle.write(f"{safe_log10(kept_probs[1][EOS_ID]):.6f}\t</s>\n")
        for tok_id in sorted(kept_probs[1]):
            if tok_id == EOS_ID:
                continue
            sym = token_to_arpa_sym(tok_id, token_offset)
            p = kept_probs[1][tok_id]
            bo = backoffs[1].get(tok_id, 1.0)
            handle.write(f"{safe_log10(p):.6f}\t{sym}\t{safe_log10(bo):.6f}\n")

        # 2..max_order grams
        for order in range(2, max_order + 1):
            handle.write(f"\n\\{order}-grams:\n")
            cur_bo = backoffs.get(order, {})
            for code in sorted(kept_probs[order]):
                p = kept_probs[order][code]
                toks = decode_ngram(code, order)
                syms = " ".join(token_to_arpa_sym(t, token_offset) for t in toks)
                if order < max_order and toks[-1] != EOS_ID:
                    bo = cur_bo.get(code, 1.0)
                    handle.write(f"{safe_log10(p):.6f}\t{syms}\t{safe_log10(bo):.6f}\n")
                else:
                    handle.write(f"{safe_log10(p):.6f}\t{syms}\n")

        handle.write("\n\\end\\\n")

    print(f"Done in {time.perf_counter()-t_start:.1f}s! Counts: {order_counts}", flush=True)
    return order_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Modified Kneser-Ney BPE ARPA LM for NeMo NGPU-LM")
    parser.add_argument("--nemo-model", type=Path, default=Path("runs/run3_clean_top8/best.nemo"))
    parser.add_argument(
        "--train-manifest",
        nargs="+",
        type=Path,
        default=[
            Path("data/full_manifest/manifests/train_fleurs_clean.jsonl"),
            Path("data/full_manifest/manifests/train_kathbath_clean.jsonl"),
            Path("data/full_manifest/manifests/train_indicvoices_clean.jsonl"),
        ],
    )
    parser.add_argument("--firewall", type=Path, default=Path("data/eval_firewall.json"))
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument(
        "--min-counts",
        nargs="+",
        type=int,
        default=None,
        help="Non-decreasing raw min_count per order (default: [1,1,1,2,...,2])",
    )
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--out-arpa", type=Path, required=True)
    parser.add_argument("--out-nemo", type=Path, default=None, help="Optional compiled NGPU-LM .nemo cache")
    args = parser.parse_args()

    if args.min_counts is None:
        min_counts = [1 if order <= 3 else 2 for order in range(1, args.order + 1)]
    else:
        min_counts = args.min_counts

    tokenizer = load_sentencepiece_from_nemo(args.nemo_model)
    vocab_size = tokenizer.get_piece_size()
    print(f"Loaded tokenizer from {args.nemo_model} (vocab_size={vocab_size})", flush=True)

    sentences = load_unique_sentences(
        args.train_manifest,
        tokenizer=tokenizer,
        firewall_path=args.firewall,
        dedup=not args.no_dedup,
    )
    build_mkn_arpa(
        sentences=sentences,
        max_order=args.order,
        min_counts=min_counts,
        out_arpa=args.out_arpa,
    )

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
