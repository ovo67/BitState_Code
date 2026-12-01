# BitState: Language Modeling with Binary Parameters and Discrete States

Reference implementation of BitState and the matched-budget language-modeling benchmarks on TinyStories and WikiText-103. The release covers validation NLL for Table 1 and Tables 9 and 11, the training-target sweep in Figure 3b, and the context-length comparison in Figure 3c and Table 15.

## Setup

Use Python 3.10 or later on Linux with a CUDA GPU that supports BF16. The reference environment uses PyTorch 2.6.0 with CUDA 12.4, Triton 3.2.0, Transformers 5.5.0, and Tokenizers 0.22.2.

```bash
python -m pip install -e .
HF_HUB_DISABLE_XET=1 python prepare_data.py
```

Preparation downloads the original TinyStories text files and WikiText-103 Raw parquet files at fixed revisions. It applies the supplied GPT-2 byte-level BPE tokenizers and verifies each little-endian uint16 stream against the experiment's SHA-256. Prepared files are stored in `data/<dataset>/`. The two validation streams contain 5,712,638 and 333,857 next-token targets, respectively. [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) · [WikiText-103 Raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)

To reconstruct the vocabularies from source, add `--rebuild-tokenizer` to the preparation command. It starts with the first 4,999 regular GPT-2 BPE entries and places EOS at the last ID. Pruning retains observed tokens, their merge dependencies, all byte symbols, and EOS. TinyStories uses the union of the training and validation token types (4,842 entries). WikiText-103 uses the training split (4,932 entries). [GPT-Neo tokenizer assets](https://huggingface.co/EleutherAI/gpt-neo-125M/tree/21def0189f5705e2521767faed922f1f15e7d7db)

## Train and evaluate

```bash
# Train and evaluate Table 1 on both datasets.
python train.py --table-1
python evaluate.py --table-1

# Train and evaluate the 20M and 40M target points in Figure 3(b).
python train.py --figure-3b
python evaluate.py --figure-3b

# Train and evaluate every model in one dataset and budget.
python train.py --dataset wikitext103 --budget 8_2
python evaluate.py --dataset wikitext103 --budget 8_2

# Train and evaluate a single recipe.
python train.py --dataset tinystories --budget 32_8 --model bitstate
python evaluate.py --dataset tinystories --budget 32_8 --model bitstate

# Inspect all recipes and storage counts without loading data or using a GPU.
python train.py --dry-run

# Score Appendix F with the 32_8 checkpoints.
python evaluate.py --context
```

Omit a selector or pass `all` to run every applicable recipe. Budgets are named `<storage Mbit>_<millions of training targets>` and use decimal units.

Table 1 includes BitState and all eleven baselines below at `8_2`, `32_8`, and `128_32` on both datasets. All models use the same prepared token streams within each dataset. Use `--model` to select one row.

| Paper model | `--model` |
| --- | --- |
| BitState | `bitstate` |
| BitNet 1-bit | `bitnet_1bit` |
| BitNet b1.58 | `bitnet_b158` |
| MatMul-free LM | `matmul_free` |
| Binary Normalized LM | `binary_normalized` |
| Transformer | `transformer` |
| GRU | `gru` |
| SSM | `ssm` |
| Mamba-3 SISO | `mamba3` |
| PTQ 16-bit | `ptq16` |
| PTQ 8-bit | `ptq8` |
| PTQ 4-bit | `ptq4` |

`--figure-3b` runs BitState, BitNet 1-bit, BitNet b1.58, MatMul-free LM, Binary Normalized LM, Transformer, GRU, SSM, and Mamba-3 SISO at `32_20` and `32_40` on both datasets. The figure's 8M-target point is covered by `--table-1 --budget 32_8`. Select a budget directly to include its Appendix D PTQ results.

| Budget | Exact training targets |
| --- | ---: |
| `8_2` | 1,999,488 |
| `32_8` | 7,999,984 |
| `32_20` | 19,994,880 |
| `32_40` | 39,999,920 |
| `128_32` | 31,999,936 |

Training samples 128-token windows using model seed 1 and data seed 1234. Results are stored in `runs/<dataset>/<budget>/<model>/`. Re-running training resumes from the latest saved optimizer state or skips a finished recipe. The endpoint checkpoint is `latest.pt`. Each PTQ recipe trains its own FP32 source Transformer and exports its packed weights at the end of training.

Evaluation writes `valid.json` with target-weighted NLL in nats, perplexity, accuracy, and the counted deployment bits. The default 128-token windows overlap by one token so each validation target is scored once. `--context` uses 1,025-token windows and writes per-position, 32-position-bin, and segment NLL to `valid-context.json`. Use `--batch-size` to fit evaluation to available memory or `--checkpoint` to point a single recipe at an original experiment checkpoint. WikiText-103 also supports `--split test`.
