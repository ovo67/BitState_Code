"""Train and evaluate fixed BitState paper recipes."""

import argparse
from dataclasses import asdict
import fcntl
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from .bitnet import BitNetConfig, BitNetLM
from .data import CORPORA, TokenStream, WINDOW
from .float_gru import FloatGRULanguageModel
from .float_ssm import FloatSSMLanguageModel
from .model import BitState
from .paper_baselines import BASELINE_MODELS, BaselineConfig
from .ptq import dequantize_state_dict, payload_bytes, quantize_state_dict
from .recipes import BUDGETS, MODELS, recipes
from .rope import FloatRoPEConfig, FloatRoPELM
from .schedule import LinearWarmupCosineDecay

CONTEXT_LENGTH = 1024


def build_model(job, context_length=WINDOW):
    torch.manual_seed(1)
    vocab, width, depth = job.vocab_size, job.width, job.depth
    if job.model == "bitstate":
        return BitState(vocab, width, *job.bitstate_constants)
    if job.model == "gru":
        return FloatGRULanguageModel(vocab, width, depth)
    if job.model == "ssm":
        return FloatSSMLanguageModel(vocab, width, depth, job.heads, 16, context_length)
    if job.model.startswith("bitnet"):
        return BitNetLM(BitNetConfig(
            vocab_size=vocab, hidden_dim=width, num_layers=depth, num_heads=job.heads,
            intermediate_dim=job.inner, max_seq_len=context_length,
            weight_bits="1" if job.model == "bitnet_1bit" else "1.58",
            float_storage_bits=16, implementation="legacy" if job.legacy_bitnet else "bitnet_b1_58",
            ternary_storage_bits=1.58 if job.mbit == 8 else math.log2(3),
        ))
    if job.model in BASELINE_MODELS:
        return BASELINE_MODELS[job.model](BaselineConfig(
            vocab, width, depth, max_seq_len=context_length, intermediate_dim=job.inner,
            num_heads=job.heads, decoder_dims=job.decoder,
        ))
    if job.model.startswith("rope"):
        return FloatRoPELM(FloatRoPEConfig(vocab, width, depth, job.heads, job.inner, context_length))

    # Import before the dry-run meta device affects dependency initialization.
    with torch.device("cpu"):
        from transformers import GPT2Config, GPT2LMHeadModel

    return GPT2LMHeadModel(GPT2Config(
        vocab_size=vocab, n_positions=WINDOW, n_ctx=WINDOW, n_embd=width, n_layer=depth,
        n_head=job.heads, n_inner=job.inner, activation_function="gelu_new",
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, layer_norm_epsilon=1e-5,
        initializer_range=0.02, bos_token_id=vocab - 1, eos_token_id=vocab - 1,
        tie_word_embeddings=True, use_cache=False,
    ))


def storage_bits(job, model):
    """Count deployment bits, including padded PTQ groups and their scales."""
    if isinstance(model, BitNetLM):
        return model.parameter_bits()["theoretical_parameter_bits"]
    if job.model in BASELINE_MODELS:
        return model.storage_bits()
    if job.ptq_bits in (1, 4, 8):
        return sum(
            math.prod(p.shape[:-1]) * math.ceil(p.shape[-1] / 128) * (128 * job.ptq_bits + 16)
            if p.ndim >= 2 else p.numel() * 16
            for p in model.parameters()
        )
    precision = 32
    if job.model == "bitstate":
        precision = 1
    elif job.ptq_bits == 16 or job.model == "rope_fp16":
        precision = 16
    return precision * sum(p.numel() for p in model.parameters())


def checked_storage(job, model):
    bits = storage_bits(job, model)
    if bits > job.mbit * 1_000_000:
        raise ValueError(f"{job.model}: {bits} bits exceeds the {job.mbit} Mbit budget")
    return bits


def forward(model, inputs, valid, bf16):
    with torch.autocast(inputs.device.type, dtype=torch.bfloat16, enabled=bf16):
        if isinstance(model, BitState):
            return model(inputs, valid)
        return model(input_ids=inputs, attention_mask=valid, use_cache=False).logits.float()


def make_optimizer(job, model):
    if job.model == "bitstate":
        return torch.optim.AdamW(model.parameters(), lr=job.lr, weight_decay=job.weight_decay)
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": job.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=job.lr, betas=(0.9, 0.95),
    )


def save_checkpoint(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(job, data, directory, device):
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / "train.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A training process is already using {directory}") from error
        train_locked(job, data, directory, device)


def train_locked(job, data, directory, device):
    latest = directory / "latest.pt"
    train_state = directory / "training.pt"
    if latest.exists():
        payload = torch.load(latest, map_location="cpu", weights_only=True)
        if payload.get("recipe") != asdict(job) or payload["step"] != job.steps:
            raise ValueError(f"{latest} does not match the requested completed recipe")
        train_state.unlink(missing_ok=True)
        print(f"{latest}: already complete", flush=True)
        return

    stream = TokenStream(data, job.dataset, "train")
    model = build_model(job).to(device)
    counted_bits = checked_storage(job, model)
    optimizer = make_optimizer(job, model)
    warmup = 0 if job.model == "bitstate" else min(job.steps - 1, max(1, job.steps // 100))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, LinearWarmupCosineDecay(job.steps, warmup, min_factor=job.lr_floor),
    )
    generator = torch.Generator(device="cpu").manual_seed(1234)
    start = 0
    if train_state.is_file():
        payload = torch.load(train_state, map_location="cpu", weights_only=True)
        if payload["recipe"] != asdict(job):
            raise ValueError(f"{train_state} does not match this training recipe")
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        generator.set_state(payload["data_rng"])
        start = payload["step"]
        del payload

    model.train()
    for step in range(start + 1, job.steps + 1):
        if job.model.startswith("bitnet") and job.mbit == 128 and step > job.steps // 2:
            optimizer.param_groups[0]["weight_decay"] = 0.0
        tokens = stream.random_batch(job.batch, generator).to(device)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        if job.model == "bitstate":
            logits = model(tokens, torch.ones_like(tokens, dtype=torch.bool))[:, :-1]
        else:
            valid = torch.ones_like(inputs, dtype=torch.bool)
            logits = forward(model, inputs, valid, job.bf16)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        bound = 5.0 if job.model == "bitstate" else 1.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), bound, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        del logits
        if step == 1 or step % 100 == 0 or step == job.steps:
            print(json.dumps({"step": step, "training_targets": step * job.batch * (WINDOW - 1),
                              "loss": loss.item(), "learning_rate": scheduler.get_last_lr()[0]}), flush=True)
        if step % 1000 == 0 and step < job.steps:
            save_checkpoint(train_state, {
                "step": step, "recipe": asdict(job), "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                "data_rng": generator.get_state(),
            })

    model = model.cpu()
    state = model.state_dict()
    if job.ptq_bits:
        state = quantize_state_dict(state, job.ptq_bits)
        if payload_bytes(state) * 8 != counted_bits:
            raise ValueError("Packed payload size differs from the recipe's storage count")
    elif job.model == "rope_fp16":
        state = model.half().state_dict()
    save_checkpoint(latest, {
        "step": job.steps, "recipe": asdict(job), "model_state": state,
        "training_targets": job.train_targets, "storage_bits": counted_bits,
    })
    train_state.unlink(missing_ok=True)
    print(f"Wrote {latest}", flush=True)


def load_model(job, checkpoint, device, context_length):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "recipe" in payload:
        if payload["recipe"] != asdict(job) or payload["step"] != job.steps:
            raise ValueError(f"{checkpoint} does not match the requested completed recipe")
    else:
        # Original study checkpoints may also be evaluated with the matching recipe.
        step = payload.get("source_step" if job.ptq_bits else "step")
        if step != job.steps:
            raise ValueError(f"{checkpoint} does not match the requested training quota")
        if job.ptq_bits and payload.get("weight_bits") != job.ptq_bits:
            raise ValueError(f"{checkpoint} does not have the requested PTQ precision")
    state = payload["model_state"]
    model = build_model(job, context_length)
    bits = checked_storage(job, model)
    if job.ptq_bits:
        actual_bits = payload_bytes(state) * 8
        if actual_bits != bits:
            raise ValueError(f"{checkpoint} has {actual_bits} packed bits, expected {bits}")
        state = dequantize_state_dict(state)
    if job.model == "bitstate":
        # Earlier checkpoints contain an empty parameter shared with an LSTM implementation.
        old_cell = state.get("initial_cell_permanence")
        if old_cell is not None and old_cell.numel() == 0:
            del state["initial_cell_permanence"]
    if job.model == "rope_fp16":
        model = model.half()
    model.load_state_dict(state)
    return model.to(device).eval(), bits


@torch.inference_mode()
def evaluate(job, data, checkpoint, split, batch_size, device, context=False):
    stream = TokenStream(data, job.dataset, split)
    steps = CONTEXT_LENGTH if context else WINDOW - 1
    if context:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model, bits = load_model(job, checkpoint, device, steps + 1)
    nll = torch.zeros(steps, dtype=torch.float64, device=device)
    count = torch.zeros(steps, dtype=torch.int64, device=device)
    correct = torch.zeros_like(count)
    for tokens, valid in stream.sequential_batches(batch_size, steps + 1):
        tokens, valid = tokens.to(device), valid.to(device)
        mask = valid[:, :-1] & valid[:, 1:]
        targets = tokens[:, 1:]
        if job.model == "bitstate" and not context:
            logits = model(tokens, valid)[:, :-1]
        else:
            logits = forward(model, tokens[:, :-1], valid[:, :-1], job.bf16 and not context)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none",
        ).reshape_as(targets)
        nll += (losses * mask).sum(dim=0, dtype=torch.float64)
        count += mask.sum(dim=0)
        correct += ((logits.argmax(dim=-1) == targets) & mask).sum(dim=0)
    observed = int(count.sum())
    expected = CORPORA[job.dataset].splits[split].tokens - 1
    if observed != expected:
        raise ValueError(f"Evaluated {observed} targets, expected {expected}")
    mean = float(nll.sum()) / observed
    result = {
        "dataset": job.dataset, "model": job.model, "budget": job.budget,
        "training_targets": job.train_targets, "storage_bits": bits, "split": split,
        "targets": observed, "window": steps + 1, "nll": mean,
        "perplexity": math.exp(mean), "accuracy": float(correct.sum()) / observed,
    }
    if context:
        quotient, remainder = divmod(expected, steps)
        counts, sums = count.tolist(), nll.tolist()
        if counts != [quotient + (i < remainder) for i in range(steps)]:
            raise ValueError("Unexpected target counts by context position")

        def interval(start, stop):
            total = sum(counts[start - 1:stop])
            return {"start": start, "end": stop, "targets": total,
                    "nll": sum(sums[start - 1:stop]) / total}

        result["positions"] = [interval(i, i) for i in range(1, steps + 1)]
        result["bins"] = [interval(i, i + 31) for i in range(1, steps + 1, 32)]
        result["segments"] = [interval(a, b) for a, b in ((1, 127), (128, 256), (257, 512), (513, 1024))]
    return result


def main(operation):
    parser = argparse.ArgumentParser(description=f"{operation.title()} BitState paper recipes")
    parser.add_argument("--dataset", choices=["all", *CORPORA], default="all")
    parser.add_argument("--budget", choices=["all", *BUDGETS], default="all")
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="Inspect recipes and storage without training or loading data")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--table-1", action="store_true", help="Select the models and budgets in Table 1")
    scope.add_argument("--figure-3b", action="store_true", help="Select the 32 Mbit / 20M and 40M runs in Figure 3(b)")
    if operation == "evaluate":
        parser.add_argument("--split", choices=("valid", "test"), default="valid")
        parser.add_argument("--checkpoint", type=Path, help="Evaluate a specific completed checkpoint for one recipe")
        parser.add_argument("--batch-size", type=int, help="Override evaluation batch size for available memory")
        scope.add_argument("--context", action="store_true", help="Run the 1,025-token validation protocol in Appendix F")
    args = parser.parse_args()
    context = getattr(args, "context", False)
    jobs = list(recipes(
        args.dataset, args.budget, args.model, context=context, table_1=args.table_1,
        figure_3b=args.figure_3b,
    ))
    if not jobs:
        parser.error("No paper recipes match the selected dataset, budget and model")
    if args.dry_run:
        for job in jobs:
            with torch.device("meta"):
                model = build_model(job)
            print(json.dumps(asdict(job) | {
                "storage_bits": checked_storage(job, model), "training_targets": job.train_targets,
            }))
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Install a CUDA build of PyTorch or use --device cpu.")
    if operation == "evaluate":
        if args.checkpoint and len(jobs) != 1:
            parser.error("--checkpoint requires a single recipe")
        if args.batch_size is not None and args.batch_size < 1:
            parser.error("--batch-size must be positive")
        if context and args.split != "valid":
            parser.error("--context evaluates the validation split")
        if any(args.split not in CORPORA[job.dataset].splits for job in jobs):
            parser.error(f"{args.split} is unavailable for one or more datasets in the selection")

    for job in jobs:
        directory = args.runs_dir / job.dataset / job.budget / job.model
        print(f"{operation}: {job.dataset} {job.budget} {job.model}", flush=True)
        if operation == "train":
            train(job, args.data_dir, directory, device)
            continue
        batch = args.batch_size or (8 if context else 32)
        checkpoint = args.checkpoint or directory / "latest.pt"
        result = evaluate(job, args.data_dir, checkpoint, args.split, batch, device, context)
        name = f"{args.split}{'-context' if context else ''}.json"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items()
                          if key not in ("positions", "bins", "segments")}), flush=True)
