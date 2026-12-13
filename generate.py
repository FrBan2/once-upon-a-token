"""
Once Upon a Token

Implements autoregressive text generation using trained
character-level and BPE Mini-GPT models.

Generation performance is measured using token and
character throughput to support tokenizer comparisons.
"""

import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from config import (
    DEVICE,
    CPU_THREADS,
    RANDOM_SEED,
    CONTEXT_LENGTH,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    DROPOUT,
    CHECKPOINT_DIR,
    RESULTS_DIR
)

from model import MiniGPT
from train import load_tokenizer


def load_model(tokenizer_type):
    """Restore a trained model and its associated tokenizer."""

    checkpoint_file = (
        Path(CHECKPOINT_DIR)
        / f"{tokenizer_type}_model.pt"
    )

    checkpoint = torch.load(
        checkpoint_file,
        map_location=DEVICE,
        weights_only=True
    )

    tokenizer = load_tokenizer(tokenizer_type)

    expected_config = {
        "context_length": CONTEXT_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT
    }

    if checkpoint["model_config"] != expected_config:
        raise ValueError(
            "Checkpoint and model configurations do not match."
        )

    if checkpoint["vocab_size"] != tokenizer.vocab_size:
        raise ValueError(
            "Checkpoint and tokenizer vocabularies do not match."
        )

    model = MiniGPT(
        checkpoint["vocab_size"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, tokenizer


@torch.inference_mode()
def generate_text(
    model,
    tokenizer,
    prompt,
    max_new_chars=300,
    temperature=0.8,
    top_k=20
):
    """Generate a text continuation from an initial prompt."""

    if not prompt:
        raise ValueError("A nonempty prompt is required.")

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if max_new_chars <= 0:
        raise ValueError("Generation length must be positive.")

    prompt_tokens = tokenizer.encode(prompt)

    context = torch.tensor(
        [prompt_tokens],
        dtype=torch.long,
        device=DEVICE
    )

    generated_tokens = []
    generated_text = ""

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    # Generate until the requested character budget is reached.
    # The token limit prevents indefinite generation.
    max_steps = max_new_chars * 4

    for _ in range(max_steps):

        # Restrict input to the model's context window.
        input_tokens = context[:, -CONTEXT_LENGTH:]

        logits, _ = model(input_tokens)

        # Use predictions from the final sequence position.
        logits = logits[:, -1, :] / temperature

        # Restrict sampling to the most probable candidates.
        if top_k is not None and top_k > 0:

            k = min(top_k, logits.size(-1))

            values, _ = torch.topk(logits, k)

            logits = logits.masked_fill(
                logits < values[:, -1:],
                float("-inf")
            )

        probabilities = F.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        context = torch.cat(
            (context, next_token),
            dim=1
        )

        generated_tokens.append(next_token.item())

        generated_text = tokenizer.decode(
            generated_tokens
        )

        if len(generated_text) >= max_new_chars:
            break

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    token_count = len(generated_tokens)
    character_count = len(generated_text)

    return {
        "prompt": prompt,
        "generated_text": generated_text,
        "full_text": prompt + generated_text,
        "generated_tokens": token_count,
        "generated_characters": character_count,
        "generation_time_seconds": elapsed_time,
        "tokens_per_second": token_count / elapsed_time,
        "characters_per_second": character_count / elapsed_time,
        "temperature": temperature,
        "top_k": top_k
    }


def compare_generation():
    """Compare model outputs using consistent generation settings."""

    torch.set_num_threads(CPU_THREADS)

    prompts = [
        "Once upon a time",
        "There was a little princess",
        "One day, a little dragon"
    ]

    results = []

    results_path = Path(RESULTS_DIR)
    results_path.mkdir(parents=True, exist_ok=True)

    for tokenizer_type in ["character", "bpe"]:

        model, tokenizer = load_model(tokenizer_type)

        print(f"\n{'=' * 60}")
        print(f"{tokenizer_type.upper()} STORY GENERATION")
        print("=" * 60)

        for prompt in prompts:

            # Reset the random seed for reproducible sampling.
            torch.manual_seed(RANDOM_SEED)

            result = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_chars=300,
                temperature=0.8,
                top_k=20
            )

            result["tokenizer"] = tokenizer_type
            results.append(result)

            print(f"\nPrompt: {prompt}")
            print(f"\nGenerated story:\n{result['full_text']}")

            print(
                f"\nGenerated tokens: "
                f"{result['generated_tokens']}"
            )

            print(
                f"Generated characters: "
                f"{result['generated_characters']}"
            )

            print(
                f"Generation time: "
                f"{result['generation_time_seconds']:.4f} seconds"
            )

            print(
                f"Tokens/sec: "
                f"{result['tokens_per_second']:.2f}"
            )

            print(
                f"Characters/sec: "
                f"{result['characters_per_second']:.2f}"
            )

            print("-" * 60)

    # Export generated samples and performance measurements.
    output_file = results_path / "generation_results.csv"

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nGeneration results saved: {output_file}")


if __name__ == "__main__":
    compare_generation()