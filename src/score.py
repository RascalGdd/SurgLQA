import re

from nltk.translate.meteor_score import meteor_score
from rouge_score.rouge_scorer import RougeScorer
from sacrebleu import corpus_bleu

anchor = re.compile(
    r"(?=(?:Around\s+\d+(?:\.\d+)?\s+seconds\s*,|From\s+\d+(?:\.\d+)?\s+to\s+\d+(?:\.\d+)?\s+seconds\s*,))",
    re.I,
)
prefix = re.compile(
    r"^\s*(?:Around\s+\d+(?:\.\d+)?\s+seconds\s*,|From\s+\d+(?:\.\d+)?\s+to\s+\d+(?:\.\d+)?\s+seconds\s*,)\s*",
    re.I,
)


def parts(txt, short):
    if short:
        return [txt.strip()]
    a = [v.strip() for v in anchor.split(txt.strip()) if v.strip()]
    if len(a) < 2:
        a = [v.strip() for v in txt.splitlines() if v.strip()]
    return [prefix.sub("", v) for v in a]


def normalize_window_bleu_answer(text):
    text = re.sub(r"\b(?:the|a|an)\b", "", text, flags=re.I)
    text = re.sub(r"\bthere (?:is|are)\b", "", text, flags=re.I)
    return re.sub(r"\s+([,.!?])", r"\1", " ".join(text.split()))


def score(rows, short, expected_questions=None):
    """Score answers after splitting them at timestamp boundaries.

    normalized_window_BLEU4 is an exploratory metric selected on the Colon-LQA
    evaluation splits. It removes articles and existential phrases from both
    sides, computes unsmoothed BLEU with whitespace tokenization per window,
    and averages window scores in proportion to their reference question counts.
    ROUGE-L, METEOR, and keyword accuracy use the original answer text.
    """
    refs = []
    preds = []
    correct = 0
    eligible = 0
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    weighted_bleu_sum = 0.0
    for row in rows:
        window_start = len(refs)
        ref = parts(row["gt"], short)
        pred = parts(row["pred"], short)
        keys = parts(row["short_answer"], short)
        for i, r in enumerate(ref):
            if not r:
                continue
            p = pred[i] if i < len(pred) else ""
            refs.append(r)
            preds.append(p)
            if i >= len(keys):
                continue
            k = [x.strip() for x in keys[i].split(",") if x.strip()]
            if len(k) != 1:
                continue
            kw = k[0].split(".")[0].lower()
            if not kw:
                continue
            eligible += 1
            pat = re.escape(kw) if " " in kw else r"\b" + re.escape(kw) + r"\b"
            correct += bool(re.search(pat, p.lower()))
        window_refs = [normalize_window_bleu_answer(r) for r in refs[window_start:]]
        window_preds = [normalize_window_bleu_answer(p) for p in preds[window_start:]]
        if window_refs:
            window_bleu = corpus_bleu(
                window_preds, [window_refs], tokenize="none", smooth_method="none"
            )
            weighted_bleu_sum += len(window_refs) * window_bleu.score
    n = len(refs)
    if expected_questions is not None and n != expected_questions:
        raise ValueError(f"Expected {expected_questions} reference answers, found {n}")
    return dict(
        normalized_window_BLEU4=weighted_bleu_sum / n,
        ROUGE_L=100
        * sum(scorer.score(r, p)["rougeL"].fmeasure for r, p in zip(refs, preds))
        / n,
        METEOR=100
        * sum(meteor_score([r.split()], p.split()) for r, p in zip(refs, preds))
        / n,
        K_ACC=100 * correct / eligible if eligible else None,
    )
