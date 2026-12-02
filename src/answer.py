import argparse
import json
import os

import av
import numpy as np
import torch
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoProcessor, AutoTokenizer, set_seed

from common import (
    BASE,
    DATA,
    GROUND_STAGE,
    OUT,
    POLICIES,
    WORLD_SIZE,
    validate_splits,
    questions,
    read_jsonl,
    records,
    rows,
    shard,
)
from ftc import build_model, prepare
from policy import BERT, Instructor, choose_indices, stats


def initialize(mode):
    model, ftc = build_model(True)
    saved = OUT / "bootstrap/ftc" if mode == "fixed" else OUT / "joint"
    set_peft_model_state_dict(
        model, load_file(str(saved / "adapter_model.safetensors"))
    )
    stat = ftc.load_state_dict(
        torch.load(saved / "ftc.pt", map_location="cpu", weights_only=True),
        strict=False,
    )
    assert (
        set(stat.missing_keys) == {"teacher.proj.weight", "teacher.proj.bias"}
        and not stat.unexpected_keys
    )
    model.cuda().eval()
    model.config.use_cache = True
    proc = AutoProcessor.from_pretrained(BASE)
    proc.video_processor.size.update(shortest_edge=401408, longest_edge=12544000)
    return model, proc


def answer(model, proc, prompt, indices, frames, fps, n):
    # Share exactly the same source picture geometry and token budget across all policies.
    video = np.stack([frames[int(i)] for i in indices])
    meta = {
        "fps": fps,
        "total_num_frames": n,
        "frames_indices": np.asarray(indices),
        "video_backend": "pyav",
    }
    enc = proc(
        text=[prompt],
        videos=[video],
        video_metadata=[meta],
        do_sample_frames=False,
        return_tensors="pt",
    )
    enc, before, after = prepare(enc, proc, True)
    enc = enc.to(model.device)
    ids = model.generate(**enc, do_sample=False, max_new_tokens=1024)
    return proc.batch_decode(ids[:, enc.input_ids.size(1) :], skip_special_tokens=True)[
        0
    ].strip(), [before, after]


def main(mode):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    set_seed(42)
    validate_splits()
    model, proc = initialize(mode)
    if mode != "fixed":
        tok = AutoTokenizer.from_pretrained(BERT)
        selector = Instructor().cuda().eval()
        selector.load_state_dict(
            torch.load(
                (OUT / "joint") / "instructor.pt", map_location="cpu", weights_only=True
            )
        )
    for split in os.environ.get(
        "SURG_SPLITS", "train,in,out" if mode == "fixed" else "in,out"
    ).split(","):
        items = rows(split)
        ground = records(GROUND_STAGE, split)
        dest = shard(mode, split, rank)
        done = {r["i"] for r in read_jsonl(dest)}
        with dest.open("a", buffering=1) as writer, torch.inference_mode():
            for i in range(rank, len(items), WORLD_SIZE):
                if i in done:
                    continue
                row, g = items[i], ground[i]
                assert row["video"] == g["video"]
                qs = questions(row)
                windows = g["windows"]
                if mode == "fixed":
                    choices = {p: [j] * len(qs) for j, p in enumerate(POLICIES)}
                else:
                    encoded = tok(
                        [q for _, q in qs],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=128,
                    ).to("cuda")
                    logits = selector(
                        encoded,
                        torch.tensor(
                            [stats(w, g["duration"]) for w in windows], device="cuda"
                        ),
                    )
                    selector_ids = logits.argmax(1).tolist()
                    choices = {
                        "full": [
                            p if w is not None else 0
                            for p, w in zip(selector_ids, windows)
                        ]
                    }
                with av.open(str(DATA / row["video"])) as c:
                    st = c.streams.video[0]
                    n = st.frames
                    fps = float(st.average_rate)
                    count = min(n, max(8, min(160, int(n / fps * 12))))
                    ids = {
                        k: choose_indices(n, fps, count, windows, p)
                        for k, p in choices.items()
                    }
                    needed = {int(j) for indices in ids.values() for j in indices}
                    frames = {}
                    for j, f in enumerate(c.decode(st)):
                        if j in needed:
                            frames[j] = f.to_ndarray(format="rgb24")
                        if len(frames) == len(needed):
                            break
                    assert len(frames) == len(needed)
                question = (
                    row["conversations"][0]["value"].removeprefix("<video>").strip()
                )
                msg = [
                    dict(
                        role="user",
                        content=[dict(type="video"), dict(type="text", text=question)],
                    )
                ]
                prompt = proc.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=True
                )
                cache = {}
                pred = {}
                budget = {}
                for name, indices in ids.items():
                    key = tuple(indices)
                    if key not in cache:
                        cache[key] = answer(
                            model, proc, prompt, indices, frames, fps, n
                        )
                    pred[name], budget[name] = cache[key]
                assert len({tuple(b) for b in budget.values()}) == 1
                writer.write(
                    json.dumps(
                        dict(
                            i=i,
                            video=row["video"],
                            pred=pred,
                            budget=budget,
                            choices=choices,
                            frame_indices={k: v.tolist() for k, v in ids.items()},
                            total_frames=n,
                        )
                    )
                    + "\n"
                )
                print(mode, split, i, budget, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fixed", "full"])
    main(ap.parse_args().mode)
