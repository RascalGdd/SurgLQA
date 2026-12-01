import json

from common import OUT, audit, records, rows
from score import score

PAPER = {
    "in": {"precision4": 74.37, "ROUGE_L": 85.03, "METEOR": 83.00, "K_ACC": 66.67},
    "out": {"precision4": 38.01, "ROUGE_L": 69.50, "METEOR": 65.85, "K_ACC": 65.73},
}

result = {"cases": audit(), "paper": PAPER, "splits": {}}
for split in ("in", "out"):
    examples = []
    for meta, r in zip(rows(split), records("full", split)):
        assert meta["video"] == r["video"]
        examples.append(
            dict(
                pred=r["pred"]["full"],
                gt=meta["conversations"][1]["value"],
                short_answer=meta["short_answer"],
            )
        )
    metrics = score(examples, False)
    assert metrics["questions"] == 750
    result["splits"][split] = metrics
(OUT / "metrics.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
