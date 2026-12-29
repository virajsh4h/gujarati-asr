# testu time pt 3!! (BPE LM & firewall edition)

import json
import math
from pathlib import Path
import sys

import pytest

# scripts/ isn't an installed package; import build_bpe_lm cleanly for offline tests.
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_bpe_lm as lm_mod  # noqa: E402


class TinyGujSP:
    """Offline stand-in for SentencePiece: digits -> <unk> (0), chars map deterministically to 1..40."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def unk_id(self) -> int:
        return 0

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch.isspace():
                continue
            if ch.isdigit():
                ids.append(0)
                continue
            if ch not in self._vocab:
                self._vocab[ch] = len(self._vocab) + 1
            ids.append(self._vocab[ch])
        return ids


def test_normalize_for_firewall_catches_digits_case_and_punct(tmp_path: Path):
    fw_path = tmp_path / "fw.json"
    fw_path.write_text(
        json.dumps(
            {
                "blocked_texts_ge3": [
                    "વર્ષ 123 માં સારું",
                    "hello world test",
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "train.jsonl"
    rows = [
        {"text": "વર્ષ ૧૨૩ માં સારું!"},  # Gujarati digits + punct -> MUST be caught by fw!
        {"text": "Hello, WORLD test!!!"},  # Mixed case + punct -> MUST be caught by fw!
        {"text": "નમસ્તે ગુજરાત મિત્રો"},  # Clean Gujarati -> MUST survive!
        {"text": "નમસ્તે ગુજરાત મિત્રો!"},  # Dedup after clean_text -> MUST skip as dup!
    ]
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    sp = TinyGujSP()
    sents = lm_mod.load_unique_sentences([manifest], tokenizer=sp, firewall_path=fw_path, dedup=True)
    assert len(sents) == 1
    assert sents[0][0] == lm_mod.BOS_ID and sents[0][-1] == lm_mod.EOS_ID


def test_script_digit_and_unk_filtering_for_text_file(tmp_path: Path):
    ext_txt = tmp_path / "ext.txt"
    ext_txt.write_text(
        "\n".join(
            [
                "ગુજરાતી વાક્ય સારું છે",  # keep
                "ગુજરાતી hello વાક્ય છે",  # drop: Latin script
                "ગુજરાતી नमस्ते વાક્ય છે",  # drop: Devanagari script
                "વર્ષ 2026 સારું છે",  # drop: ASCII digit
                "વર્ષ ૨૦૨૬ સારું છે",  # drop: Gujarati digit
                "ગુજરાતી સફળ છે",  # keep
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sp = TinyGujSP()
    corpus = lm_mod.load_corpus_flat([], tokenizer=sp, firewall_path=None, text_files=[ext_txt])
    assert corpus.num_sentences == 2

    # Also verify <unk> rejection even when no digit/foreign script triggers first.
    class UnkOnXSP(TinyGujSP):
        def encode(self, text: str) -> list[int]:
            return [0] if "ઞ" in text else super().encode(text)

    ext_unk = tmp_path / "ext_unk.txt"
    ext_unk.write_text("અ આ ઞ\nઅ આ ઇ\n", encoding="utf-8")
    corpus_unk = lm_mod.load_corpus_flat([], tokenizer=UnkOnXSP(), firewall_path=None, text_files=[ext_unk])
    assert corpus_unk.num_sentences == 1


def test_synthetic_mkn_arpa_and_prob_sum_verification(tmp_path: Path):
    # Rich synthetic corpus across 4-grams with pruning min_counts=[1,1,1,2]
    sents = [
        [lm_mod.BOS_ID, 1, 2, 3, 4, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 3, 5, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 3, 4, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 6, 4, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 2, 3, 4, 5, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 2, 3, 5, 1, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 3, 4, 5, 1, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 6, 2, 3, 4, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 3, 4, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 2, 3, 4, 1, lm_mod.EOS_ID],
    ]
    arpa_compact = tmp_path / "compact.arpa"
    arpa_dict = tmp_path / "dict.arpa"
    lm_mod.build_mkn_arpa(sents, max_order=4, min_counts=[1, 1, 1, 2], out_arpa=arpa_compact)
    lm_mod._build_mkn_dict(sents, max_order=4, min_counts=[1, 1, 1, 2], out_arpa=arpa_dict)

    rep_c = lm_mod.verify_arpa_prob_sums(arpa_compact, vocab_size=50, max_contexts=2000, tol=0.005)
    rep_d = lm_mod.verify_arpa_prob_sums(arpa_dict, vocab_size=50, max_contexts=2000, tol=0.005)
    assert rep_c["passed"] and rep_c["max_abs_err"] < 1e-4
    assert rep_d["passed"] and rep_d["max_abs_err"] < 1e-4
    # Compact vectorized engine and dict reference must emit identical header counts & probs!
    assert rep_c["header_counts"] == rep_d["header_counts"]
    assert math.isclose(rep_c["unigram_sum"], rep_d["unigram_sum"], abs_tol=1e-6)
    assert math.isclose(rep_c["bos_sum"], rep_d["bos_sum"], abs_tol=1e-6)


def test_verify_arpa_catches_bad_prob_and_missing_backoff(tmp_path: Path):
    sents = [
        [lm_mod.BOS_ID, 1, 2, 3, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 4, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 2, 3, 1, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 3, 1, 2, lm_mod.EOS_ID],
    ]
    arpa = tmp_path / "clean.arpa"
    lm_mod.build_mkn_arpa(sents, max_order=3, min_counts=[1, 1, 1], out_arpa=arpa)
    text = arpa.read_text(encoding="utf-8")

    # 1. Corrupt a bigram probability so its context sums far from 1.0
    lines = text.splitlines()
    mutated = []
    did_corrupt = False
    for line in lines:
        if not did_corrupt and line.startswith("-") and "<s> " in line:
            parts = line.split("\t")
            parts[0] = "-0.010000"  # ~0.977 probability on a single child -> blows past 1.0!
            mutated.append("\t".join(parts))
            did_corrupt = True
        else:
            mutated.append(line)
    bad_prob = tmp_path / "bad_prob.arpa"
    bad_prob.write_text("\n".join(mutated) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="probability sum"):
        lm_mod.verify_arpa_prob_sums(bad_prob, vocab_size=50, tol=0.01)

    # 2. Drop backoff weight on a bigram context that has order-3 children
    mutated_bo = []
    order = 0
    dropped_bo = False
    for line in lines:
        if line.startswith("\\") and line.endswith("-grams:"):
            order = int(line[1:].split("-")[0])
        if order == 2 and not dropped_bo and len(line.split("\t")) == 3 and not line.split("\t")[1].endswith("</s>"):
            parts = line.split("\t")
            mutated_bo.append("\t".join(parts[:2]))  # drop backoff column!
            dropped_bo = True
        else:
            mutated_bo.append(line)
    assert dropped_bo
    bad_bo = tmp_path / "bad_bo.arpa"
    bad_bo.write_text("\n".join(mutated_bo) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing|Non-finite|backoff"):
        lm_mod.verify_arpa_prob_sums(bad_bo, vocab_size=50, tol=0.01)


def test_mix_arpa_models_prob_sums_valid(tmp_path: Path):
    s_in = [
        [lm_mod.BOS_ID, 1, 2, 3, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 4, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 3, lm_mod.EOS_ID],
    ]
    s_ext = [
        [lm_mod.BOS_ID, 1, 2, 5, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 5, 6, 3, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 2, 5, 6, lm_mod.EOS_ID],
    ]
    a = tmp_path / "in.arpa"
    b = tmp_path / "ext.arpa"
    m = tmp_path / "mix.arpa"
    lm_mod.build_mkn_arpa(s_in, max_order=3, min_counts=[1, 1, 1], out_arpa=a)
    lm_mod.build_mkn_arpa(s_ext, max_order=3, min_counts=[1, 1, 1], out_arpa=b)
    lm_mod.mix_arpa_models(a, b, in_domain_mix=0.5, out_arpa=m)
    rep = lm_mod.verify_arpa_prob_sums(m, vocab_size=50, tol=0.005)
    assert rep["passed"] and rep["max_abs_err"] < 1e-4


def test_order8_uint64_keys_above_2_to_53_verify_cleanly(tmp_path: Path):
    # Regression test: np.searchsorted(uint64_arr, python_int) loses precision above 2^53!
    sents = [
        [lm_mod.BOS_ID, 1, 2, 3, 4, 5, 6, 7, 8, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 3, 4, 5, 6, 7, 9, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 1, 2, 3, 4, 5, 6, 7, 8, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 10, 20, 30, 40, 50, 60, 70, 80, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 10, 20, 30, 40, 50, 60, 70, 81, lm_mod.EOS_ID],
        [lm_mod.BOS_ID, 10, 20, 30, 40, 50, 60, 70, 80, lm_mod.EOS_ID],
    ]
    arpa = tmp_path / "ord8.arpa"
    lm_mod.build_mkn_arpa(sents, max_order=8, min_counts=[1, 1, 1, 1, 1, 1, 1, 1], out_arpa=arpa)
    rep = lm_mod.verify_arpa_prob_sums(arpa, vocab_size=100, tol=0.005)
    assert rep["passed"] and rep["max_abs_err"] < 1e-4


def test_nfkc_roman_numerals_rejected(tmp_path: Path):
    ext_txt = tmp_path / "roman.txt"
    ext_txt.write_text(
        "\n".join(
            [
                "Ⅰ ગુજરાતી વાક્ય છે",
                "Ⅴ ગુજરાતી વાક્ય છે",
                "Ⅹ ગુજરાતી વાક્ય છે",
                "Ⅺ ગુજરાતી વાક્ય છે",
                "ગુજરાતી શુદ્ધ વાક્ય છે",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    corpus = lm_mod.load_corpus_flat([], tokenizer=TinyGujSP(), firewall_path=None, text_files=[ext_txt])
    assert corpus.num_sentences == 1


def test_pruned_mkn_bo_gt1_explicitly_verified(tmp_path: Path):
    # Craft pruned counts where kept high-order MKN discounts below backed-off lower-order prob -> bo > 1.0.
    sents = []
    for i in range(4):
        sents.append([lm_mod.BOS_ID, 1, 2, 3, 4, lm_mod.EOS_ID])
    for w in range(5, 25):
        sents.append([lm_mod.BOS_ID, 1, 2, 3, w, lm_mod.EOS_ID])
        sents.append([lm_mod.BOS_ID, 10, 2, 3, w, lm_mod.EOS_ID])
        sents.append([lm_mod.BOS_ID, 11, 2, 3, w, lm_mod.EOS_ID])
    for w in (3, 4, 5, 6):
        sents.append([lm_mod.BOS_ID, 2, 3, w, 1, lm_mod.EOS_ID])
        sents.append([lm_mod.BOS_ID, 2, 3, w, 7, lm_mod.EOS_ID])
    arpa = tmp_path / "pruned_bo_gt1.arpa"
    lm_mod.build_mkn_arpa(sents, max_order=4, min_counts=[1, 1, 2, 3], out_arpa=arpa)

    # Confirm at least one emitted backoff weight is strictly > 1.0 (log10(bo) > 0).
    has_gt1 = False
    for line in arpa.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and float(parts[2]) > 0.0:
            has_gt1 = True
            break
    assert has_gt1, "Synthetic fixture should trigger bo > 1.0"

    rep = lm_mod.verify_arpa_prob_sums(arpa, vocab_size=100, max_contexts=2000, tol=0.005)
    assert rep["passed"] and rep["bo_gt1_checked"] > 0 and rep["bo_gt1_max_err"] < 1e-4


def test_mix_arpa_models_disjoint_vocabs_and_bo_gt1(tmp_path: Path):
    # Completely disjoint token IDs {1,2,3} vs {4,5,6} + heavy pruning on order 3 triggering bo > 1.0.
    s_in = [[lm_mod.BOS_ID, 1, 2, 3, lm_mod.EOS_ID]] * 3
    for _ in range(1):
        s_in.extend(
            [
                [lm_mod.BOS_ID, 1, 2, 1, lm_mod.EOS_ID],
                [lm_mod.BOS_ID, 1, 2, 2, lm_mod.EOS_ID],
                [lm_mod.BOS_ID, 1, 3, 1, lm_mod.EOS_ID],
                [lm_mod.BOS_ID, 2, 3, 1, lm_mod.EOS_ID],
                [lm_mod.BOS_ID, 3, 2, 1, lm_mod.EOS_ID],
            ]
        )
    s_ext = [[lm_mod.BOS_ID, 4, 5, 6, lm_mod.EOS_ID]] * 3
    for _ in range(1):
        s_ext.extend(
            [
                [lm_mod.BOS_ID, 4, 5, 4, lm_mod.EOS_ID],
                [lm_mod.BOS_ID, 4, 5, 5, lm_mod.EOS_ID],
                [lm_mod.BOS_ID, 4, 6, 4, lm_mod.EOS_ID],
                [lm_mod.BOS_ID, 5, 6, 4, lm_mod.EOS_ID],
                [lm_mod.BOS_ID, 6, 5, 4, lm_mod.EOS_ID],
            ]
        )
    a = tmp_path / "disjoint_a.arpa"
    b = tmp_path / "disjoint_b.arpa"
    m = tmp_path / "disjoint_mix.arpa"
    lm_mod.build_mkn_arpa(s_in, max_order=3, min_counts=[1, 1, 2], out_arpa=a)
    lm_mod.build_mkn_arpa(s_ext, max_order=3, min_counts=[1, 1, 2], out_arpa=b)
    lm_mod.mix_arpa_models(a, b, in_domain_mix=0.5, out_arpa=m)
    rep = lm_mod.verify_arpa_prob_sums(m, vocab_size=50, max_contexts=2000, tol=0.005)
    assert rep["passed"] and rep["max_abs_err"] < 1e-4


def test_verify_pure_gujarati_unigrams_rejects_latin_and_guj_digits(tmp_path: Path):
    class FakePieceSP:
        def __init__(self, pieces: dict[int, str]) -> None:
            self._pieces = pieces

        def get_piece_size(self) -> int:
            return 200

        def id_to_piece(self, tid: int) -> str:
            return self._pieces[tid]

    def write_uni(path: Path, tok_ids: list[int]) -> None:
        lines = ["\\data\\", f"ngram 1={len(tok_ids) + 3}", "", "\\1-grams:"]
        lines.append("-6.000000\t<unk>\t0.000000")
        lines.append("-99.000000\t<s>\t0.000000")
        lines.append("-1.000000\t</s>")
        for tid in tok_ids:
            lines.append(f"-1.000000\t{lm_mod.token_to_arpa_sym(tid, lm_mod.DEFAULT_TOKEN_OFFSET)}\t0.000000")
        lines.extend(["", "\\end\\"])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    clean_arpa = tmp_path / "pure_guj.arpa"
    write_uni(clean_arpa, [1, 2])
    sp_ok = FakePieceSP({1: "▁ક", 2: "છે"})
    assert lm_mod.verify_pure_gujarati_unigrams(clean_arpa, sp_ok) == ["▁ક", "છે"]

    bad_latin = tmp_path / "bad_latin.arpa"
    write_uni(bad_latin, [1, 2, 3, 4, 5])
    sp_latin = FakePieceSP({1: "▁ક", 2: "છે", 3: "I", 4: "V", 5: "X"})
    with pytest.raises(ValueError, match="Non-Gujarati unigrams"):
        lm_mod.verify_pure_gujarati_unigrams(bad_latin, sp_latin)

    bad_digit = tmp_path / "bad_digit.arpa"
    write_uni(bad_digit, [1, 2, 6])
    sp_digit = FakePieceSP({1: "▁ક", 2: "છે", 6: "૦"})
    with pytest.raises(ValueError, match="Non-Gujarati unigrams"):
        lm_mod.verify_pure_gujarati_unigrams(bad_digit, sp_digit)


