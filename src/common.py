import json
import os
import re
from pathlib import Path

DATA = Path(os.environ.get("COLON_LQA_DATA", "data/Colon-LQA"))
OUT = Path(os.environ.get("SURGLQA_OUTPUT", "runs/colon-lqa"))
OUT.mkdir(parents=True, exist_ok=True)
BASE = os.environ.get("SURGLQA_QA_MODEL", "Qwen/Qwen3-VL-2B-Instruct")
GROUND_MODEL = os.environ.get("SURGLQA_GROUND_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
BERT = os.environ.get("SURGLQA_BERT_MODEL", "google-bert/bert-base-uncased")
GROUND_STAGE = "ground"
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
PAT = re.compile(r"Around ([\d.]+) seconds,\s*(.*)", re.I)
SPLITS = {"train": "train", "in": "val_in", "out": "val_out"}
POLICIES = ["uniform", "dense", "gaussian", "u_shape"]


def rows(split):
    return json.loads((DATA / f"windows_qwen_{SPLITS[split]}.json").read_text())


def questions(row):
    lines = row["conversations"][0]["value"].splitlines()
    assert lines[0] == "<video>"
    parsed = [PAT.fullmatch(s) for s in lines[1:]]
    assert all(parsed)
    return [(float(m[1]), m[2]) for m in parsed]


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def shard(stage, split, rank):
    return OUT / f"{stage}-{split}-{rank}.jsonl"


def records(stage, split):
    data = sorted(
        (r for path in OUT.glob(f"{stage}-{split}-*.jsonl") for r in read_jsonl(path)),
        key=lambda r: r["i"],
    )
    assert [r["i"] for r in data] == list(range(len(rows(split))))
    return data


def audit():
    cases = {s: {Path(r["video"]).name.split("_")[0] for r in rows(s)} for s in SPLITS}
    assert cases["train"].isdisjoint(cases["in"]) and cases["in"] == cases["out"]
    assert [r["video"] for r in rows("in")] == [r["video"] for r in rows("out")]
    return {s: sorted(c) for s, c in cases.items()}
