# [MICCAI 2026] SurgLQA: Scalable Long-Horizon Surgical Video Question Answering

Diandian Guo, Xikai Yang, Ruiyang Li, **Jialun Pei** (corresponding author), and Pheng-Ann Heng

The Chinese University of Hong Kong · [jialunpei@cuhk.edu.hk](mailto:jialunpei@cuhk.edu.hk)

[Paper](https://papers.miccai.org/miccai-2026/1014-Paper0680.html) · [Video demo](https://github.com/user-attachments/assets/fef04460-cab6-4d87-8ac1-b246620fc05f) · [Colon-LQA application](https://docs.google.com/forms/d/e/1FAIpQLSdVcpR8brAMJ3k-LyI8O51oKSLLNxzBaWMdnGDZw4O5rf6H4w/viewform) · [Training and evaluation](#training-and-evaluation)

[![SurgLQA framework showing FTC and TMS](assets/framework.png)](assets/framework.pdf)

## Abstract

Surgical Video Question Answering (VideoQA) provides a promising paradigm for dynamic intraoperative interpretation, enabling real-time decision support and context-aware retrieval in clinical environments. Nevertheless, existing approaches are predominantly restricted to images or short clips, limiting their ability to model long-range procedural dynamics and causal dependencies across extended surgical workflows. To address this challenge, we propose SurgLQA, a unified long-horizon VideoQA framework for scalable surgical reasoning. This framework incorporates Faithful Temporal Consolidation (FTC), which leverages intrinsic temporal cues to construct compact long-range representations while preserving fine-grained temporal fidelity. Further, we develop Temporally-Grounded Multi-Policy Scaling (TMS), an adaptive test-time inference paradigm that strategically adjusts policy-level reasoning capacity within temporally grounded contexts. To facilitate systematic evaluation, we restructured a long-duration colonoscopy VideoQA benchmark, Colon-LQA, and conducted extensive experiments on Colon-LQA and REAL-Colon-VQA. Experimental results demonstrate that our approach achieves consistent performance gains in long-range reasoning with temporally grounded inference. Code link: [SurgLQA](https://github.com/RascalGdd/SurgLQA).

## Getting started

### Installation

Use Python 3.10 on Linux with CUDA. Install the dependencies in a fresh environment and download the WordNet resources used by METEOR. Install FFmpeg with shared libraries for the video reader.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4
```

### Prepare Colon-LQA

[Request access to Colon-LQA](https://docs.google.com/forms/d/e/1FAIpQLSdVcpR8brAMJ3k-LyI8O51oKSLLNxzBaWMdnGDZw4O5rf6H4w/viewform) using your educational email address. After you submit the application, Google Drive will email you a private download invitation.

Extract `Colon-LQA.zip` from the repository root.

```bash
unzip Colon-LQA.zip -d data
```

The archive expands to the following layout. Keep the videos alongside the annotations so their relative paths resolve.

```text
data/Colon-LQA/
├── windows_mp4/              # Video windows
├── windows_qwen_train.json   # Training questions and answers
├── windows_qwen_val_in.json  # In-template evaluation
└── windows_qwen_val_out.json # Out-of-template evaluation
```

## Training and evaluation

### Train on four GPUs

Run the following commands from the repository root. `COLON_LQA_DATA` defaults to `data/Colon-LQA`, and `SURGLQA_OUTPUT` defaults to `runs/colon-lqa`. Use a fresh output directory for each new training run. Use the same directory for its evaluation.

```bash
export COLON_LQA_DATA="$PWD/data/Colon-LQA"
export SURGLQA_OUTPUT="$PWD/runs/colon-lqa"
export NPROC_PER_NODE=4
bash scripts/train.sh
```

Training first fits a candidate FTC and LoRA answer model. It then estimates training intervals with the frozen 8B model and evaluates four sampling policies on each training window. Per-question ROUGE-L against training answers provides supervision for the BERT instructor. Final joint training initializes the answer model from the public 2B checkpoint, selects frames with the instructor, and optimizes answer prediction, masked reconstruction, and policy cross-entropy. The four-GPU configuration uses three epochs and an effective batch size of 16 video windows.

### Evaluate a checkpoint

To evaluate the training run above, keep the same environment and run

```bash
bash scripts/test.sh
```

For evaluation from an existing trained checkpoint, put its `adapter_config.json`, `adapter_model.safetensors`, `ftc.pt`, and `instructor.pt` in `$SURGLQA_OUTPUT/joint/` under a fresh output directory and run `bash scripts/test.sh`. The script generates grounding proposals and greedy answers for both templates. It saves answers, selected frame indices and policies in `full-in-*.jsonl` and `full-out-*.jsonl`, and writes aggregate metrics to `metrics.json`.

The evaluation reports `normalized_window_BLEU4`, `ROUGE_L`, `METEOR`, and `K_ACC` for each split. The first is an exploratory metric selected after comparing scoring rules on the Colon-LQA evaluation splits. It removes English articles and the phrases “there is” and “there are” from predictions and references, computes unsmoothed BLEU-4 with whitespace tokenization within each video window, and weights each window by its number of evaluated questions.

### Model configuration

The model loaders use `Qwen/Qwen3-VL-2B-Instruct` for answers, `Qwen/Qwen3-VL-8B-Instruct` for temporal grounding, and `google-bert/bert-base-uncased` for the policy instructor. For offline use, point `SURGLQA_QA_MODEL`, `SURGLQA_GROUND_MODEL`, and `SURGLQA_BERT_MODEL` at the respective local model directories.

## Citation

```bibtex
@InProceedings{GuoDia_SurgLQA_MICCAI2026,
  author = { Guo, Diandian AND Yang, Xikai AND Li, Ruiyang AND Pei, Jialun AND Heng, Pheng-Ann},
  title = { { SurgLQA: Scalable Long-Horizon Surgical Video Question Answering } },
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
  year = {2026},
  publisher = {Springer Nature Switzerland},
  volume = {LNCS 16892},
  month = {September},
  page = {552 -- 562}
}
```
