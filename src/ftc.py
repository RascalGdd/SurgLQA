import json
import os

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common import BASE, DATA, OUT

RESULTS = OUT / "bootstrap"


def encode_training_window(row, processor):
    user, assistant = row["conversations"]
    question = user["value"].removeprefix("<video>").strip()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": str(DATA / row["video"])},
                {"type": "text", "text": question},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant["value"]}],
        },
    ]
    batch = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt"
    )
    ids = batch["input_ids"]
    # Mask the user prompt and train on the assistant answer and its closing delimiter.
    marker = processor.tokenizer.encode(
        "<|im_start|>assistant" + chr(10), add_special_tokens=False
    )
    sequence = ids[0].tolist()
    starts = [
        i + len(marker)
        for i in range(len(sequence) - len(marker) + 1)
        if sequence[i : i + len(marker)] == marker
    ]
    assert len(starts) == 1
    labels = ids.clone()
    labels[:, : starts[0]] = -100
    batch["labels"] = labels
    return batch


class TemporalEmbedding(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher
        # One learned residual for each pair of adjacent temporal blocks.
        self.encoder = nn.Sequential(
            nn.Conv3d(3, 16, (2, 3, 3), stride=(2, 1, 1), padding=(0, 1, 1)),
            nn.SiLU(),
            nn.Conv3d(16, 3, 1),
        )
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)
        width = teacher.embed_dim
        self.retrieve = nn.Conv1d(width, 2 * width, 3, padding=1, groups=width)
        self.grid = None

    def encode(self, paired):
        a, b = paired.chunk(2, dim=-1)

        def block(x):
            return x.reshape(
                -1,
                3,
                self.teacher.temporal_patch_size,
                self.teacher.patch_size,
                self.teacher.patch_size,
            )

        x = torch.cat([block(a), block(b)], dim=2)
        y = (block(a) + block(b)) * 0.5 + self.encoder(x)
        return self.teacher(y.flatten(1))

    def forward(self, paired):
        from torch.utils.checkpoint import checkpoint

        z = torch.cat(
            [
                checkpoint(self.encode, b, use_reentrant=False)
                if self.training
                else self.encode(b)
                for b in paired.split(256)
            ]
        )
        if self.training:
            time = int(self.grid[0, 0])
            series = z.view(time, -1, z.size(-1)).permute(1, 2, 0)
            mask = torch.rand(series.size(0), 1, time, device=z.device) < 0.15
            if not mask.any():
                mask[0, 0, 0] = True
            mask_flat = mask[:, 0].T.reshape(-1)
            reconstructed = self.retrieve(series.masked_fill(mask, 0)).permute(2, 0, 1)
            reconstructed = reconstructed.reshape(-1, z.size(-1), 2)[mask_flat]
            with torch.no_grad():
                target = torch.stack(
                    [self.teacher(b) for b in paired[mask_flat].chunk(2, dim=-1)],
                    dim=-1,
                )
            self.loss = F.mse_loss(reconstructed.float(), target.float())
        return z


def build_model(on):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    ftc = None
    if on:
        vision = model.base_model.model.model.visual
        ftc = TemporalEmbedding(vision.patch_embed).to(torch.bfloat16)
        vision.patch_embed = ftc

        def capture(module, args, kwargs):
            ftc.grid = kwargs["grid_thw"] if "grid_thw" in kwargs else args[1]

        vision.register_forward_pre_hook(capture, with_kwargs=True)
    return model, ftc


def prepare(data, processor, on):
    grid = data["video_grid_thw"]
    assert grid.shape == (1, 3)
    t, h, w = map(int, grid[0])
    ids = data["input_ids"][0]
    original = int((ids == processor.video_token_id).sum())
    assert original == t * h * w // 4 and original > 0
    if not on:
        return data, original, original
    pixels = data["pixel_values_videos"].reshape(t, h * w, -1)
    if t % 2:
        pixels = torch.cat([pixels, pixels[-1:]], dim=0)
    data["pixel_values_videos"] = torch.cat(
        [pixels[::2], pixels[1::2]], dim=-1
    ).flatten(0, 1)
    # Each time block has its own timestamp + visual span. Keep the leading
    # timestamp of each pair, along with one visual span for the merged tokens.
    starts = (ids == processor.vision_start_token_id).nonzero().flatten().tolist()
    end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    ends = (ids == end_id).nonzero().flatten().tolist()
    assert len(starts) == len(ends) == t
    keep = torch.ones_like(ids, dtype=torch.bool)
    for i in range(1, t, 2):
        keep[ends[i - 1] + 1 : ends[i] + 1] = False
    for key in (
        "input_ids",
        "labels",
        "attention_mask",
        "mm_token_type_ids",
        "token_type_ids",
    ):
        if key in data:
            data[key] = data[key][:, keep]
    data["video_grid_thw"] = grid.clone()
    data["video_grid_thw"][0, 0] = (t + 1) // 2
    remaining = int((data["input_ids"] == processor.video_token_id).sum())
    assert remaining == ((t + 1) // 2) * h * w // 4
    return data, original, remaining


class Windows(torch.utils.data.Dataset):
    def __init__(self, processor, on):
        self.rows = json.loads((DATA / "windows_qwen_train.json").read_text())
        self.processor = processor
        self.on = on

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        data = encode_training_window(self.rows[i], self.processor)
        data, _, _ = prepare(data, self.processor, self.on)
        assert torch.any(data["labels"] != -100)
        return dict(data)


class LossTrainer(Trainer):
    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        result = model(**inputs)
        loss = result.loss if self.ftc is None else result.loss + 0.05 * self.ftc.loss
        return (loss, result) if return_outputs else loss


def collate(items):
    return items[0]


def main():
    set_seed(42)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    on = True
    out = RESULTS / "ftc"
    out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(BASE)
    vp = processor.video_processor
    vp.fps, vp.min_frames, vp.max_frames = 12, 8, 160
    vp.size.update(shortest_edge=401408, longest_edge=12544000)
    model, ftc = build_model(on)
    model.config.use_cache = False
    model.enable_input_require_grads()
    opts = TrainingArguments(
        str(out),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=5e-4,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=42,
        data_seed=42,
        dataloader_num_workers=2,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
    )
    trainer = LossTrainer(
        model=model,
        args=opts,
        train_dataset=Windows(processor, on),
        data_collator=collate,
    )
    trainer.ftc = ftc
    metrics = trainer.train().metrics
    trainer.save_model(str(out))
    trainer.save_state()
    if trainer.is_world_process_zero():
        if ftc is not None:
            torch.save(
                {
                    k: v.cpu()
                    for k, v in ftc.state_dict().items()
                    if not k.startswith("teacher.")
                },
                out / "ftc.pt",
            )
        (out / "training_metrics.json").write_text(json.dumps(metrics))


if __name__ == "__main__":
    main()
