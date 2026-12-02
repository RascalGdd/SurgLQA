import json
import os
import re

import av
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from common import (
    DATA,
    GROUND_MODEL,
    GROUND_STAGE,
    WORLD_SIZE,
    validate_splits,
    questions,
    read_jsonl,
    rows,
    shard,
)
from temporal_windows import centered_windows

PROMPT = """For EACH question above, find the minimal time interval [start, central, end] in seconds where the evidence is best visible. The central time is the timestamp in that question. Use an interval between 1 and 1.2 seconds long where possible. Return one triple per question in the same order, as a JSON array. No extra text."""
number = r"-?\d+(?:\.\d+)?"
array = re.compile(
    r"\[\s*(" + number + r")\s*,\s*(" + number + r")\s*,\s*(" + number + r")\s*\]"
)
obj = re.compile(r"\{[^{}]*\}")


def match(raw, qs, duration):
    triples = [tuple(map(float, m)) for m in array.findall(raw)]
    for fragment in obj.findall(raw):
        try:
            x = json.loads(fragment)
            triples.append(tuple(float(x[k]) for k in ("start", "central", "end")))
        except (KeyError, ValueError, TypeError):
            continue
    valid = [
        (max(0, a), c, min(duration, b))
        for a, c, b in triples
        if a <= c <= b and 0 <= c <= duration and min(duration, b) > max(0, a)
    ]
    edges = sorted(
        (abs(c - t), abs(j - i), j, i)
        for j, (_, c, _) in enumerate(valid)
        for i, (t, _) in enumerate(qs)
        if abs(c - t) <= 0.61
    )
    matched = [None] * len(qs)
    used = set()
    for _, __, j, i in edges:
        if matched[i] is None and j not in used:
            matched[i] = valid[j]
            used.add(j)
    return matched


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    validate_splits()
    backbone = GROUND_MODEL
    processor = AutoProcessor.from_pretrained(backbone)
    processor.video_processor.fps = 4
    processor.video_processor.max_frames = 96
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            backbone, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    for split in os.environ.get("SURG_SPLITS", "train,in,out").split(","):
        items = rows(split)
        path = shard(GROUND_STAGE, split, rank)
        done = {r["i"] for r in read_jsonl(path)}
        with path.open("a", buffering=1) as writer, torch.inference_mode():
            for i in range(rank, len(items), WORLD_SIZE):
                if i in done:
                    continue
                row = items[i]
                video = DATA / row["video"]
                qs = questions(row)
                text = (
                    row["conversations"][0]["value"].removeprefix("<video>").strip()
                    + "\n"
                    + PROMPT
                )
                msg = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": str(video)},
                            {"type": "text", "text": text},
                        ],
                    }
                ]
                inp = processor.apply_chat_template(
                    msg,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)
                ids = model.generate(**inp, max_new_tokens=768, do_sample=False)
                raw = processor.batch_decode(
                    ids[:, inp.input_ids.size(1) :], skip_special_tokens=True
                )[0]
                with av.open(str(video)) as stream:
                    v = stream.streams.video[0]
                    dur = v.frames / float(v.average_rate)
                windows = match(raw, qs, dur)
                windows = centered_windows(dict(duration=dur, windows=windows), 0.5)[
                    "windows"
                ]
                writer.write(
                    json.dumps(
                        dict(
                            i=i,
                            video=row["video"],
                            raw=raw,
                            windows=windows,
                            duration=dur,
                        )
                    )
                    + "\n"
                )
                print(
                    split, i, sum(w is not None for w in windows), len(qs), flush=True
                )


if __name__ == "__main__":
    main()
