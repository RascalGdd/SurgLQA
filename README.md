# SurgLQA: Scalable Long-Horizon Surgical Video Question Answering

**MICCAI 2026** · [Paper on arXiv](https://arxiv.org/abs/2605.17915)

## Authors

Diandian Guo, Xikai Yang, Ruiyang Li, **Jialun Pei** (corresponding author), and Pheng-Ann Heng

The Chinese University of Hong Kong · [jialunpei@cuhk.edu.hk](mailto:jialunpei@cuhk.edu.hk)

SurgLQA answers timestamped questions about long surgical videos. Faithful Temporal Consolidation (FTC) compresses visual tokens and learns to reconstruct masked features. Temporally-Grounded Multi-Policy Scaling (TMS) locates evidence and selects a sampling policy for each question before the model generates answers for the video window.

![Overview of FTC and TMS](assets/framework.png)

[Watch the video demonstration](https://github.com/user-attachments/assets/fef04460-cab6-4d87-8ac1-b246620fc05f)

## Colon-LQA data

Extract the separately distributed `Colon-LQA.zip` under `data/`. Keep the relative paths from the annotations. The archive contains 261 MP4 files and three JSON files.

| Split | Annotation file | Video windows | Questions | Cases |
|---|---|---:|---:|---|
| Train | `windows_qwen_train.json` | 223 | 4,450 | 002-001 through 002-005 |
| In-template validation | `windows_qwen_val_in.json` | 38 | 750 | 002-006 |
| Out-of-template validation | `windows_qwen_val_out.json` | 38 | 750 | 002-006 |

Both validation templates reference the same 38 videos. Each JSON record points to a file in `windows_mp4/`. Its user turn supplies timestamped questions, its assistant turn supplies reference answers, and validation records include keywords for scoring.

```bash
unzip Colon-LQA.zip -d data
```

## Installation

The reproduction used Python 3.10 on Linux, CUDA, and four NVIDIA H200 GPUs. Install the dependencies in a fresh environment and download the WordNet resources used by METEOR. Install FFmpeg with shared libraries for the video reader.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4
```

The model loaders use `Qwen/Qwen3-VL-2B-Instruct` for answers, `Qwen/Qwen3-VL-8B-Instruct` for temporal grounding, and `google-bert/bert-base-uncased` for the policy instructor. For offline use, point `SURGLQA_QA_MODEL`, `SURGLQA_GROUND_MODEL`, and `SURGLQA_BERT_MODEL` at the respective local model directories.

## Train and evaluate

Run the following commands from the repository root. `COLON_LQA_DATA` defaults to `data/Colon-LQA`, and `SURGLQA_OUTPUT` defaults to `runs/colon-lqa`. Use a fresh output directory for each new training run. Use the same directory for its evaluation.

```bash
export COLON_LQA_DATA="$PWD/data/Colon-LQA"
export SURGLQA_OUTPUT="$PWD/runs/colon-lqa"
export NPROC_PER_NODE=4
bash scripts/train.sh
bash scripts/test.sh
```

Training first fits a candidate FTC and LoRA answer model. It then estimates training intervals with the frozen 8B model and evaluates four sampling policies on each training window. Per-question ROUGE-L against training answers provides supervision for the BERT instructor. Final joint training initializes the answer model from the public 2B checkpoint, selects frames with the instructor, and optimizes answer prediction, masked reconstruction, and policy cross-entropy. The four-GPU configuration uses three epochs and an effective batch size of 16 video windows.

For evaluation from an existing trained checkpoint, put its `adapter_config.json`, `adapter_model.safetensors`, `ftc.pt`, and `instructor.pt` in `$SURGLQA_OUTPUT/joint/` under a fresh output directory and run `bash scripts/test.sh`. The script generates grounding proposals and greedy answers for both templates. It saves answers, selected frame indices and policies in `full-in-*.jsonl` and `full-out-*.jsonl`, and writes aggregate metrics to `metrics.json`.

## Evaluation reference

| Template | Run | 4-gram precision | ROUGE-L | METEOR | Keyword accuracy |
|---|---|---:|---:|---:|---:|
| In | Paper, Table 1 | 74.37 | 85.03 | 83.00 | 66.67 |
| In | Reproduction | 74.15 | 85.17 | 83.34 | 67.47 |
| Out | Paper, Table 1 | 38.01 | 69.50 | 65.85 | 65.73 |
| Out | Reproduction | 38.22 | 70.04 | 66.63 | 67.33 |

The table uses corpus 4-gram precision to reproduce the archived scoring convention. The evaluation JSON also reports standard corpus BLEU-4. The reproduction fixes window half-width at 0.5 seconds and allocates 40% of sampling density to the global background. Both templates use the same trained weights.

## Citation

```bibtex
@article{guo2026surglqa,
  title   = {SurgLQA: Scalable Long-Horizon Surgical Video Question Answering},
  author  = {Guo, Diandian and Yang, Xikai and Li, Ruiyang and Pei, Jialun and Heng, Pheng-Ann},
  journal = {arXiv preprint arXiv:2605.17915},
  year    = {2026}
}
```
