import json
import random

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, set_seed

from common import BERT, GROUND_STAGE, OUT, POLICIES, validate_splits, questions, records, rows


def choose_indices(n, fps, count, windows, policies):
    """Mix a uniform video-wide distribution with equally weighted local proposals."""
    uniform = np.linspace(0, n - 1, count).round().astype(int)
    if all(p == 0 or w is None for p, w in zip(policies, windows)):
        return uniform
    ticks = np.arange(n) / fps
    mass = np.full(n, 0.40 / n)
    for w, p in zip(windows, policies):
        if w is None or p == 0:
            mass += 0.60 / (len(windows) * n)
            continue
        a, c, b = w
        half = max((b - a) / 2, 1 / fps)
        if p == 1:
            component = ((ticks >= a) & (ticks <= b)).astype(float)
        elif p == 2:
            component = np.exp(-0.5 * ((ticks - c) / max(half / 2, 1 / fps)) ** 2)
        elif p == 3:
            sigma = max(half / 4, 1 / fps)
            component = np.exp(-0.5 * ((ticks - a) / sigma) ** 2) + np.exp(
                -0.5 * ((ticks - b) / sigma) ** 2
            )
        else:
            raise ValueError(p)
        if component.sum() == 0:
            component[np.abs(ticks - c).argmin()] = 1.0
        mass += 0.60 * component / (len(windows) * component.sum())
    indices = np.searchsorted(
        mass.cumsum(), np.linspace(0, mass.sum(), count), side="left"
    ).clip(0, n - 1)
    # Project quantiles to strictly increasing source frames, preserving frame budget.
    indices = np.maximum.accumulate(indices - np.arange(count)) + np.arange(count)
    return np.minimum(indices, n - count + np.arange(count)).astype(int)


def stats(w, duration):
    if w is None:
        return [0.0, 0.0, 0.0, 0.0]
    a, c, b = w
    return [1.0, c / max(duration, 0.01), b - a, c - a]


class Instructor(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(BERT)
        self.head = nn.Linear(self.bert.config.hidden_size + 4, len(POLICIES))

    def forward(self, tokens, features):
        return self.head(
            torch.cat([self.bert(**tokens).pooler_output, features], dim=1)
        )


def fit():
    from rouge_score.rouge_scorer import RougeScorer

    from score import parts

    set_seed(42)
    validate_splits()
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    data = []
    target_dir = OUT
    for row, g, p in zip(
        rows("train"), records(GROUND_STAGE, "train"), records("fixed", "train")
    ):
        assert row["video"] == g["video"] == p["video"]
        qs = questions(row)
        ref = parts(row["conversations"][1]["value"], False)
        assert len(qs) == len(ref)
        predictions = [parts(p["pred"][name], False) for name in POLICIES]
        for j, (_, q) in enumerate(qs):
            if g["windows"][j] is None:
                continue
            rewards = np.array(
                [
                    scorer.score(ref[j], v[j] if j < len(v) else "")["rougeL"].fmeasure
                    for v in predictions
                ]
            )
            if np.ptp(rewards) < 1e-6:
                continue
            winners = (rewards >= rewards.max() - 1e-6).astype(float)
            data.append(
                dict(
                    question=q,
                    question_index=j,
                    stats=stats(g["windows"][j], g["duration"]),
                    target=(winners / winners.sum()).tolist(),
                    video=row["video"],
                )
            )
    assert data, "No discriminative training labels from valid predicted intervals"
    (target_dir / "instructor_labels.jsonl").write_text(
        "".join(json.dumps(d) + "\n" for d in data)
    )
    tok = AutoTokenizer.from_pretrained(BERT)
    net = Instructor().cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-5)
    rng = random.Random(42)
    losses = []
    for epoch in range(10):
        rng.shuffle(data)
        total = 0.0
        for i in range(0, len(data), 16):
            batch = data[i : i + 16]
            inp = tok(
                [r["question"] for r in batch],
                truncation=True,
                padding=True,
                max_length=128,
                return_tensors="pt",
            ).to("cuda")
            pred = net(inp, torch.tensor([r["stats"] for r in batch], device="cuda"))
            loss = nn.functional.cross_entropy(
                pred, torch.tensor([r["target"] for r in batch], device="cuda")
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(data))
    torch.save(net.state_dict(), target_dir / "instructor.pt")
    (target_dir / "instructor_training.json").write_text(
        json.dumps(
            dict(n=len(data), losses=losses, policy_order=POLICIES),
            indent=2,
        )
    )


if __name__ == "__main__":
    fit()
