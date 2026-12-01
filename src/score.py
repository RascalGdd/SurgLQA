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


def score(rows, short):
    refs = []
    preds = []
    correct = 0
    eligible = 0
    emitted = 0
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    for row in rows:
        ref = parts(row["gt"], short)
        pred = parts(row["pred"], short)
        keys = parts(row["short_answer"], short)
        for i, r in enumerate(ref):
            if not r:
                continue
            p = pred[i] if i < len(pred) else ""
            refs.append(r)
            preds.append(p)
            emitted += bool(p)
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
    bleu = corpus_bleu(preds, [refs])
    n = len(refs)
    return dict(
        windows=len(rows),
        questions=n,
        answered=emitted,
        keyword_denominator=eligible,
        BLEU4=bleu.score,
        precision4=bleu.precisions[3],
        ROUGE_L=100
        * sum(scorer.score(r, p)["rougeL"].fmeasure for r, p in zip(refs, preds))
        / n,
        METEOR=100
        * sum(meteor_score([r.split()], p.split()) for r, p in zip(refs, preds))
        / n,
        K_ACC=100 * correct / eligible if eligible else None,
    )
