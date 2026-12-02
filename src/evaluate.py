import json

from common import OUT, questions, records, rows, validate_splits
from score import score

validate_splits()
result = {"splits": {}}
for split in ("in", "out"):
    examples = []
    annotations = rows(split)
    for meta, r in zip(annotations, records("full", split)):
        assert meta["video"] == r["video"]
        examples.append(
            dict(
                pred=r["pred"]["full"],
                gt=meta["conversations"][1]["value"],
                short_answer=meta["short_answer"],
            )
        )
    metrics = score(examples, False)
    assert metrics["questions"] == sum(len(questions(row)) for row in annotations)
    result["splits"][split] = {
        key: metrics[key] for key in ("normalized_window_BLEU4", "ROUGE_L", "METEOR", "K_ACC")
    }
(OUT / "metrics.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
