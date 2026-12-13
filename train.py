"""
Once Upon a Token

Implements a shared training and validation pipeline for
character-level and BPE language models.

Training metrics and model checkpoints are saved to
support reproducible experiments and comparative analysis.
"""

import math
import time
import csv
from pathlib import Path

import torch
from tqdm import tqdm

from config import (
    DEVICE,
    CPU_THREADS,
    RANDOM_SEED,
    DATA_DIR,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    CONTEXT_LENGTH,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    DROPOUT,
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_ITERS,
    EVAL_INTERVAL,
    EVAL_ITERS
)

from tokenizer import CharacterTokenizer, BPETokenizer
from model import MiniGPT


def load_tokenizer(tokenizer_type):
    """Restore the tokenizer associated with an experiment."""

    data_path = Path(DATA_DIR)

    if tokenizer_type == "character":
        tokenizer = CharacterTokenizer()
    elif tokenizer_type == "bpe":
        tokenizer = BPETokenizer()
    else:
        raise ValueError("Unsupported tokenizer type.")

    tokenizer.load(
        data_path / f"{tokenizer_type}_tokenizer.json"
    )

    return tokenizer


def load_data(tokenizer):
    """Encode the training and validation datasets."""

    data_path = Path(DATA_DIR)

    train_text = (data_path / "train.txt").read_text(
        encoding="utf-8"
    )

    val_text = (data_path / "val.txt").read_text(
        encoding="utf-8"
    )

    train_data = torch.tensor(
        tokenizer.encode(train_text),
        dtype=torch.long
    )

    val_data = torch.tensor(
        tokenizer.encode(val_text),
        dtype=torch.long
    )

    # Preserve tokenization statistics for normalized metrics.
    statistics = {
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "train_tokens": len(train_data),
        "val_tokens": len(val_data)
    }

    return train_data, val_data, statistics


def get_batch(data, generator):
    """Sample input sequences and shifted prediction targets."""

    indices = torch.randint(
        0,
        len(data) - CONTEXT_LENGTH,
        (BATCH_SIZE,),
        generator=generator
    )

    x = torch.stack([
        data[i:i + CONTEXT_LENGTH]
        for i in indices
    ])

    y = torch.stack([
        data[i + 1:i + CONTEXT_LENGTH + 1]
        for i in indices
    ])

    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    """Estimate average training and validation loss."""

    results = {}
    model.eval()

    # Fixed evaluation samples support repeatable comparisons.
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED + 1)

    for split, data in [
        ("train", train_data),
        ("validation", val_data)
    ]:

        losses = []

        for _ in range(EVAL_ITERS):
            x, y = get_batch(data, generator)
            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


def bits_per_character(loss, tokens, characters):
    """Estimate normalized cross-entropy in bits per character."""

    return (loss / math.log(2)) * (tokens / characters)


def train_model(tokenizer_type):
    """Train and evaluate a GPT model using the selected tokenizer."""

    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(CPU_THREADS)

    checkpoint_path = Path(CHECKPOINT_DIR)
    results_path = Path(RESULTS_DIR)

    checkpoint_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(tokenizer_type)

    train_data, val_data, statistics = load_data(
        tokenizer
    )

    model = MiniGPT(tokenizer.vocab_size).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    metrics = []
    training_time = 0.0

    print(f"\n{'=' * 60}")
    print(f"Training {tokenizer_type.upper()} Mini-GPT")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Vocabulary: {tokenizer.vocab_size:,}")
    print(f"Parameters: {model.parameter_count():,}")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")
    print(f"Iterations: {MAX_ITERS}\n")

    experiment_start = time.perf_counter()

    progress = tqdm(
        range(MAX_ITERS + 1),
        desc="Training"
    )

    for step in progress:

        # Evaluate the initial model and subsequent training milestones.
        if step % EVAL_INTERVAL == 0 or step == MAX_ITERS:

            losses = estimate_loss(
                model,
                train_data,
                val_data
            )

            tokens_processed = (
                step * BATCH_SIZE * CONTEXT_LENGTH
            )

            metrics.append({
                "tokenizer": tokenizer_type,
                "step": step,
                "train_loss": losses["train"],
                "val_loss": losses["validation"],
                "train_bpc": bits_per_character(
                    losses["train"],
                    statistics["train_tokens"],
                    statistics["train_chars"]
                ),
                "val_bpc": bits_per_character(
                    losses["validation"],
                    statistics["val_tokens"],
                    statistics["val_chars"]
                ),
                "training_time_seconds": training_time,
                "tokens_processed": tokens_processed,
                "tokens_per_second": (
                    tokens_processed / training_time
                    if training_time > 0 else 0
                ),
                "model_parameters": model.parameter_count(),
                "vocab_size": tokenizer.vocab_size
            })

            tqdm.write(
                f"Step {step:5d} | "
                f"Train loss: {losses['train']:.4f} | "
                f"Val loss: {losses['validation']:.4f}"
            )

        if step == MAX_ITERS:
            continue

        # Synchronize GPU operations when measuring elapsed time.
        if DEVICE == "cuda":
            torch.cuda.synchronize()

        step_start = time.perf_counter()

        x, y = get_batch(train_data, generator)

        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        training_time += time.perf_counter() - step_start

    experiment_time = time.perf_counter() - experiment_start

    # Save trained weights and the associated model configuration.
    checkpoint_file = (
        checkpoint_path / f"{tokenizer_type}_model.pt"
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_type": tokenizer_type,
        "iterations": MAX_ITERS,
        "model_config": {
            "context_length": CONTEXT_LENGTH,
            "embedding_dim": EMBEDDING_DIM,
            "num_heads": NUM_HEADS,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT
        }
    }, checkpoint_file)

    # Export recorded metrics for comparative analysis.
    metrics_file = (
        results_path / f"{tokenizer_type}_metrics.csv"
    )

    with metrics_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=metrics[0].keys()
        )

        writer.writeheader()
        writer.writerows(metrics)

    print("\nTraining complete.")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Experiment time: {experiment_time:.2f} seconds")
    print(f"Final training loss: {metrics[-1]['train_loss']:.4f}")
    print(f"Final validation loss: {metrics[-1]['val_loss']:.4f}")
    print(f"Final validation BPC: {metrics[-1]['val_bpc']:.4f}")

    print(
        f"Training throughput: "
        f"{metrics[-1]['tokens_per_second']:.2f} tokens/sec"
    )

    print(f"Checkpoint saved: {checkpoint_file}")
    print(f"Metrics saved: {metrics_file}")

    return model, metrics


if __name__ == "__main__":
    train_model("character")
    train_model("bpe")