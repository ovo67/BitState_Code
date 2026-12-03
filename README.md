# BitState: Language Modeling with Binary Parameters and Discrete States

Code for the paper by Shiguang Wu and Quanming Yao. [arXiv:2612.01664](https://arxiv.org/abs/2612.01664)

## Setup

Use Python 3.10 or later on Linux and a CUDA GPU with BF16 support. We tested with PyTorch 2.6.0 (CUDA 12.4), Triton 3.2.0, Transformers 5.5.0, and Tokenizers 0.22.2.

```bash
python -m pip install -e .
HF_HUB_DISABLE_XET=1 python prepare_data.py
```

The preparation script downloads TinyStories and WikiText-103 Raw at fixed revisions and writes the token streams to `data/`. It checks each stream against the SHA-256 hash from our experiments. [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) · [WikiText-103 Raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)

The vocabularies are included. To rebuild them, add `--rebuild-tokenizer`. We prune a 5,000-token GPT-2 BPE vocabulary using the training and validation splits for TinyStories (4,842 tokens) and the training split for WikiText-103 (4,932 tokens). [Source tokenizer](https://huggingface.co/EleutherAI/gpt-neo-125M/tree/21def0189f5705e2521767faed922f1f15e7d7db)

## Running the experiments

For a single run, pass a dataset, budget, and model. This example trains the 8 Mbit BitState model on WikiText-103.

```bash
python train.py --dataset wikitext103 --budget 8_2 --model bitstate
python evaluate.py --dataset wikitext103 --budget 8_2 --model bitstate
```

Use `tinystories` or `wikitext103` for `--dataset`. A budget such as `32_20` means 32 Mbit of parameter storage and about 20 million next-token targets.

| Budget | Training targets |
| --- | ---: |
| `8_2` | 1,999,488 |
| `32_8` | 7,999,984 |
| `32_20` | 19,994,880 |
| `32_40` | 39,999,920 |
| `128_32` | 31,999,936 |

The available model names are `bitstate`, `transformer`, `gru`, `ssm`, `mamba3`, `bitnet_1bit`, `bitnet_b158`, `matmul_free`, `binary_normalized`, `ptq16`, `ptq8`, `ptq4`, `ptq1`, `rope_fp32`, and `rope_fp16`. Leaving out `--model` runs every model for the selected setting. Add `--dry-run` to see which configurations and storage counts a command selects.

### Results in the paper

```bash
# Table 1, both datasets and all three storage budgets
python train.py --table-1
python evaluate.py --table-1

# Figure 3(b), the 20M and 40M points at 32 Mbit
python train.py --figure-3b
python evaluate.py --figure-3b

# Figure 3(c), including the RoPE runs at 32 Mbit / 8M
python train.py --budget 32_8
python evaluate.py --context
```

The 8M point in Figure 3(b) comes from Table 1. For the PTQ results in Appendix D, select a budget directly. Each PTQ run trains a separate FP32 source Transformer before quantizing it.

Training uses 128-token windows, model seed 1, and data seed 1234. Each run saves its checkpoints in `runs/<dataset>/<budget>/<model>/`. Re-run the same training command to resume an interrupted run.

Evaluation reads `latest.pt` and writes NLL, perplexity, accuracy, and storage bits to `valid.json`. Use `--split test` for the WikiText-103 test set, `--checkpoint` to specify another checkpoint for a single run, or `--batch-size` to adjust memory use. The context evaluation writes `valid-context.json` with NLL by prefix length and the 32-position bins used in Figure 3(c).

## Citation

```bibtex
@misc{wu2026bitstatelanguagemodelingbinary,
  title         = {{BitState}: Language Modeling with Binary Parameters and Discrete States},
  author        = {Wu, Shiguang and Yao, Quanming},
  year          = {2026},
  eprint        = {2612.01664},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.01664}
}
```
