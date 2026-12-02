"""Train the QA adapter and FTC on question-conditioned V*, with policy CE."""

import json
import os
from collections import defaultdict

import av
import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from common import (
    BASE,
    DATA,
    GROUND_STAGE,
    OUT,
    validate_splits,
    questions,
    read_jsonl,
    records,
    rows,
)
from ftc import build_model, prepare
from policy import BERT, Instructor, choose_indices, stats


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.qa, ftc = build_model(True)
        self.qa.config.use_cache = False
        self.qa.enable_input_require_grads()
        self.qa.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.selector = Instructor()
        self.selector.load_state_dict(
            torch.load(OUT / "instructor.pt", map_location="cpu", weights_only=True)
        )
        self.processor = AutoProcessor.from_pretrained(BASE)
        self.processor.video_processor.size.update(
            shortest_edge=401408, longest_edge=12544000
        )
        self.tokenizer = AutoTokenizer.from_pretrained(BERT)

    def forward(self, row, ground, targets):
        device = next(self.selector.parameters()).device
        qs = [q for _, q in questions(row)]
        windows = ground["windows"]
        features = [stats(w, ground["duration"]) for w in windows]
        tokens = self.tokenizer(
            qs, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(device)
        logits = self.selector(tokens, torch.tensor(features, device=device))
        # The sampler uses discrete decisions. Policy gradients come from the explicit CE term.
        policies = [
            p if w else 0 for p, w in zip(logits.detach().argmax(1).tolist(), windows)
        ]
        indices = []
        labels = []
        for j, target in targets.items():
            assert qs[j] == target["question"] and features[j] == target["stats"]
            indices.append(j)
            labels.append(target["target"])
        loss_policy = (
            nn.functional.cross_entropy(
                logits[indices], torch.tensor(labels, device=device)
            )
            if indices
            else logits.sum() * 0
        )
        with av.open(str(DATA / row["video"])) as container:
            stream = container.streams.video[0]
            n, fps = stream.frames, float(stream.average_rate)
            count = min(n, max(8, min(160, int(n / fps * 12))))
            ids = choose_indices(n, fps, count, windows, policies)
            needed = set(ids.tolist())
            frames = []
            for j, frame in enumerate(container.decode(stream)):
                if j in needed:
                    frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) == count:
                    break
            assert len(frames) == count
        question = row["conversations"][0]["value"].removeprefix("<video>").strip()
        messages = [
            dict(
                role="user",
                content=[dict(type="video"), dict(type="text", text=question)],
            )
        ]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt],
            videos=[np.stack(frames)],
            do_sample_frames=False,
            video_metadata=[
                dict(
                    fps=fps,
                    total_num_frames=n,
                    frames_indices=ids,
                    video_backend="pyav",
                )
            ],
            return_tensors="pt",
        )
        inputs, _, _ = prepare(inputs, self.processor, True)
        text = row["conversations"][1]["value"]
        suffix = self.processor.tokenizer(
            text + "<|im_end|>", add_special_tokens=False, return_tensors="pt"
        ).input_ids
        prompt_ids = inputs.input_ids
        inputs["labels"] = torch.cat([torch.full_like(prompt_ids, -100), suffix], dim=1)
        inputs["input_ids"] = torch.cat([prompt_ids, suffix], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs.input_ids)
        for key in ("mm_token_type_ids", "token_type_ids"):
            if key in inputs:
                inputs[key] = torch.cat([inputs[key], torch.zeros_like(suffix)], dim=1)
        result = self.qa(**inputs.to(device))
        ret = self.qa.base_model.model.model.visual.patch_embed.loss
        return result.loss.float(), ret.float(), loss_policy.float()


def main():
    torch.distributed.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    set_seed(42)
    validate_splits()
    items = rows("train")
    ground = records(GROUND_STAGE, "train")
    targets = defaultdict(dict)
    for r in read_jsonl(OUT / "instructor_labels.jsonl"):
        target = targets[r["video"]]
        assert r["question_index"] not in target
        target[r["question_index"]] = r
    net = Joint().cuda()
    model = DistributedDataParallel(
        net, device_ids=[rank], find_unused_parameters=False
    )
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in net.qa.parameters() if p.requires_grad], lr=5e-4),
            dict(params=net.selector.parameters(), lr=2e-5),
        ],
        weight_decay=0.01,
    )
    sampler = DistributedSampler(items, shuffle=True, seed=42)
    accumulation = 4
    steps_per_epoch = (len(sampler) + accumulation - 1) // accumulation
    scheduler = get_cosine_schedule_with_warmup(opt, 2, 3 * steps_per_epoch)
    dest = OUT / "joint"
    dest.mkdir(exist_ok=True)
    history = []
    for epoch in range(3):
        sampler.set_epoch(epoch)
        for k, i in enumerate(sampler):
            assert items[i]["video"] == ground[i]["video"]
            qa, ret, policy = model(items[i], ground[i], targets[items[i]["video"]])
            loss = qa + 0.05 * ret + policy
            assert torch.isfinite(loss)
            (
                loss
                / min(accumulation, len(sampler) - (k // accumulation) * accumulation)
            ).backward()
            if (k + 1) % accumulation == 0 or k + 1 == len(sampler):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                metrics = torch.stack([qa, ret, policy]).detach()
                torch.distributed.all_reduce(metrics)
                if rank == 0:
                    record = dict(
                        epoch=epoch + 1,
                        step=len(history) + 1,
                        last_microbatch_losses=(
                            metrics / torch.distributed.get_world_size()
                        ).tolist(),
                    )
                    history.append(record)
                    print(record, flush=True)
    if rank == 0:
        net.qa.save_pretrained(dest)
        ftc = net.qa.base_model.model.model.visual.patch_embed
        torch.save(
            {
                k: v.cpu()
                for k, v in ftc.state_dict().items()
                if not k.startswith("teacher.")
            },
            dest / "ftc.pt",
        )
        torch.save(net.selector.state_dict(), dest / "instructor.pt")
        (dest / "training.json").write_text(json.dumps(history, indent=2))
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
