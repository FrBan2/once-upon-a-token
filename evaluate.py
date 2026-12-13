"""
Once Upon a Token

Evaluates experimental results from character-level and
BPE Mini-GPT models.

Generates comparative visualizations and summary statistics
for tokenization, training, convergence, and inference.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from config import RESULTS_DIR, DATA_DIR, PLOTS_DIR
from train import load_tokenizer


# Maintain consistent model colors across all visualizations.
COLORS = {
    "Character": "#2563EB",
    "BPE": "#9333EA"
}


def load_results(results_dir):
    """Load training and generation experiment results."""

    results_path = Path(results_dir)

    character = pd.read_csv(
        results_path / "character_metrics.csv"
    )

    bpe = pd.read_csv(
        results_path / "bpe_metrics.csv"
    )

    generation = pd.read_csv(
        results_path / "generation_results.csv"
    )

    return character, bpe, generation


def save_plot(fig, plots_dir, filename):
    """Save a publication-quality figure."""

    output_path = Path(plots_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    fig.savefig(
        output_path / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Plot saved: {output_path / filename}")


def comparison_bar(values, title, ylabel, filename, plots_dir):
    """Generate a two-model comparison bar chart."""

    labels = list(values.keys())
    measurements = list(values.values())

    fig, ax = plt.subplots(figsize=(7, 4.5))

    bars = ax.bar(
        labels,
        measurements,
        color=[COLORS[label] for label in labels],
        width=0.5
    )

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)

    ax.bar_label(
        bars,
        labels=[
            f"{value:,.2f}".rstrip("0").rstrip(".")
            for value in measurements
        ],
        padding=4
    )

    ax.set_ylim(0, max(measurements) * 1.20)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_plot(fig, plots_dir, filename)


def plot_convergence(character, bpe, plots_dir):
    """Compare normalized validation loss throughout training."""

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        character["step"],
        character["val_bpc"],
        label="Character GPT",
        color=COLORS["Character"],
        linewidth=2
    )

    ax.plot(
        bpe["step"],
        bpe["val_bpc"],
        label="BPE GPT",
        color=COLORS["BPE"],
        linewidth=2
    )

    ax.set_title(
        "Estimated Validation Bits per Character"
        fontweight="bold"
    )

    ax.set_xlabel("Training Iterations")
    ax.set_ylabel("Bits per Character")
    ax.legend()
    ax.grid(alpha=0.2)

    save_plot(
        fig,
        plots_dir,
        "01_validation_bpc.png"
    )


def plot_training_loss(character, bpe, plots_dir):
    """Compare training and validation loss within each model."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4.5)
    )

    experiments = [
        ("Character", character),
        ("BPE", bpe)
    ]

    for ax, (name, data) in zip(axes, experiments):

        ax.plot(
            data["step"],
            data["train_loss"],
            color=COLORS[name],
            label="Training Loss"
        )

        ax.plot(
            data["step"],
            data["val_loss"],
            color=COLORS[name],
            linestyle="--",
            label="Validation Loss"
        )

        ax.set_title(f"{name} GPT")
        ax.set_xlabel("Training Iterations")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Training and Validation Loss",
        fontweight="bold"
    )

    save_plot(
        fig,
        plots_dir,
        "02_training_validation_loss.png"
    )


def build_summary(character, bpe, generation):
    """Calculate final metrics for each tokenizer experiment."""

    train_text = (
        Path(DATA_DIR) / "train.txt"
    ).read_text(encoding="utf-8")

    summary = []

    experiments = [
        ("Character", character),
        ("BPE", bpe)
    ]

    for name, data in experiments:

        final = data.iloc[-1]

        best = data.loc[
            data["val_bpc"].idxmin()
        ]

        tokenizer = load_tokenizer(name.lower())

        dataset_tokens = len(
            tokenizer.encode(train_text)
        )

        chars_per_token = (
            len(train_text) / dataset_tokens
        )

        generated = generation[
            generation["tokenizer"].str.lower()
            == name.lower()
        ]

        summary.append({
            "model": name,
            "iterations": int(final["step"]),
            "vocab_size": int(final["vocab_size"]),
            "model_parameters": int(
                final["model_parameters"]
            ),
            "dataset_characters": len(train_text),
            "dataset_tokens": dataset_tokens,
            "characters_per_token": chars_per_token,
            "training_time_seconds": final[
                "training_time_seconds"
            ],
            "training_tokens_processed": int(
                final["tokens_processed"]
            ),
            "training_tokens_per_second": final[
                "tokens_per_second"
            ],
            "estimated_training_chars_per_second": (
                final["tokens_per_second"]
                * chars_per_token
            ),
            "final_train_loss": final["train_loss"],
            "final_val_loss": final["val_loss"],
            "final_val_bpc": final["val_bpc"],
            "best_val_bpc": best["val_bpc"],
            "best_val_step": int(best["step"]),
            "average_generation_tokens": generated[
                "generated_tokens"
            ].mean(),
            "average_generation_characters": generated[
                "generated_characters"
            ].mean(),
            "average_generation_time": generated[
                "generation_time_seconds"
            ].mean(),
            "average_generation_tokens_per_second": generated[
                "tokens_per_second"
            ].mean(),
            "average_generation_chars_per_second": generated[
                "characters_per_second"
            ].mean()
        })

    return pd.DataFrame(summary)


def plot_comparisons(summary, plots_dir):
    """Generate comparative efficiency and performance figures."""

    indexed = summary.set_index("model")

    comparisons = [
        (
            "dataset_tokens",
            "Dataset Tokenization Efficiency",
            "Total Tokens",
            "03_dataset_tokens.png"
        ),
        (
            "model_parameters",
            "Trainable Model Parameters",
            "Parameter Count",
            "04_model_parameters.png"
        ),
        (
            "training_time_seconds",
            "Total Training Time",
            "Seconds",
            "05_training_time.png"
        ),
        (
            "estimated_training_chars_per_second",
            "Estimated Training Text Throughput",
            "Characters per Second",
            "06_training_text_throughput.png"
        ),
        (
            "average_generation_chars_per_second",
            "Text Generation Throughput",
            "Characters per Second",
            "07_generation_speed.png"
        )
    ]

    for metric, title, ylabel, filename in comparisons:

        comparison_bar(
            indexed[metric].to_dict(),
            title,
            ylabel,
            filename,
            plots_dir
        )


def print_findings(summary):
    """Display key comparative experimental findings."""

    indexed = summary.set_index("model")

    character = indexed.loc["Character"]
    bpe = indexed.loc["BPE"]

    token_reduction = (
        1 - bpe["dataset_tokens"]
        / character["dataset_tokens"]
    ) * 100

    parameter_increase = (
        bpe["model_parameters"]
        / character["model_parameters"] - 1
    ) * 100

    training_time_change = (
        bpe["training_time_seconds"]
        / character["training_time_seconds"] - 1
    ) * 100

    bpc_reduction = (
        1 - bpe["final_val_bpc"]
        / character["final_val_bpc"]
    ) * 100

    generation_speedup = (
        bpe["average_generation_chars_per_second"]
        / character["average_generation_chars_per_second"]
    )

    generation_token_reduction = (
        1 - bpe["average_generation_tokens"]
        / character["average_generation_tokens"]
    ) * 100

    print("\n" + "=" * 60)
    print("EXPERIMENTAL FINDINGS")
    print("=" * 60)

    print(
        f"BPE dataset token reduction: "
        f"{token_reduction:.2f}%"
    )

    print(
        f"BPE parameter increase: "
        f"{parameter_increase:.2f}%"
    )

    print(
        f"BPE training time change: "
        f"{training_time_change:+.2f}%"
    )

    print(
        f"BPE validation BPC reduction: "
        f"{bpc_reduction:.2f}%"
    )

    print(
        f"BPE generation speedup: "
        f"{generation_speedup:.2f}x"
    )

    print(
        f"BPE generation token reduction: "
        f"{generation_token_reduction:.2f}%"
    )

    print("\nBest recorded validation steps:")

    for name, row in indexed.iterrows():

        print(
            f"{name}: {row['best_val_bpc']:.4f} BPC "
            f"at iteration {int(row['best_val_step']):,}"
        )


def evaluate_experiment(
    results_dir=RESULTS_DIR,
    plots_dir=PLOTS_DIR
):
    """Analyze experimental results and export visualizations."""

    character, bpe, generation = load_results(
        results_dir
    )

    summary = build_summary(
        character,
        bpe,
        generation
    )

    plot_convergence(character, bpe, plots_dir)

    plot_training_loss(character, bpe, plots_dir)

    plot_comparisons(summary, plots_dir)

    summary_file = (
        Path(results_dir) / "experiment_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False
    )

    print_findings(summary)

    print(f"\nSummary saved: {summary_file}")
    print("Evaluation complete.")

    return summary


if __name__ == "__main__":
    evaluate_experiment()