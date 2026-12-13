"""
Once Upon a Token

Central execution interface for Mini-GPT tokenization
experiments.

Supports dataset preparation, tokenizer training, model
training, story generation, and experimental analysis
through interactive and command-line interfaces.
"""

import argparse
from pathlib import Path

from config import (
    DATA_DIR,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    DEVICE,
    MAX_ITERS
)

from dataset import prepare_dataset
from tokenizer import compare_tokenizers
from train import train_model
from generate import compare_generation
from evaluate import evaluate_experiment


def prepare_data():
    """Download the dataset and train both tokenizers."""

    prepare_dataset()
    compare_tokenizers()


def train_models():
    """Train the baseline and modified Mini-GPT models."""

    train_model("character")
    train_model("bpe")


def run_experiment():
    """Execute the complete comparative experiment."""

    prepare_data()
    train_models()
    compare_generation()
    evaluate_experiment()


def show_status():
    """Display configuration and project artifact availability."""

    print("\n" + "=" * 60)
    print("PROJECT STATUS")
    print("=" * 60)

    print(f"Training device: {DEVICE}")
    print(f"Configured training iterations: {MAX_ITERS:,}")

    files = [
        Path(DATA_DIR) / "train.txt",
        Path(DATA_DIR) / "val.txt",
        Path(DATA_DIR) / "character_tokenizer.json",
        Path(DATA_DIR) / "bpe_tokenizer.json",
        Path(CHECKPOINT_DIR) / "character_model.pt",
        Path(CHECKPOINT_DIR) / "bpe_model.pt",
        Path(RESULTS_DIR) / "character_metrics.csv",
        Path(RESULTS_DIR) / "bpe_metrics.csv",
        Path(RESULTS_DIR) / "generation_results.csv",
        Path(RESULTS_DIR) / "experiment_summary.csv"
    ]

    print("\nProject artifacts:")

    for file in files:
        status = "AVAILABLE" if file.exists() else "MISSING"
        print(f"[{status}] {file}")


def confirm_training():
    """Confirm operations that replace existing training artifacts."""

    print(
        f"\nThis operation will train models for "
        f"{MAX_ITERS:,} iterations each."
    )

    print(
        "Existing model checkpoints and corresponding "
        "results may be overwritten."
    )

    return input("Continue? (y/n): ").strip().lower() == "y"


def interactive_menu():
    """Provide an interactive interface for project operations."""

    while True:

        print("\n" + "=" * 60)
        print("ONCE UPON A TOKEN")
        print("Mini-GPT Tokenization Experiments")
        print("=" * 60)

        print("1. Prepare dataset and train tokenizers")
        print("2. Train character Mini-GPT")
        print("3. Train BPE Mini-GPT")
        print("4. Train both models")
        print("5. Generate and compare stories")
        print("6. Evaluate results and generate graphs")
        print("7. Run complete experiment")
        print("8. Show project status")
        print("0. Exit")

        choice = input("\nSelect an option: ").strip()

        try:

            if choice == "1":
                print(
                    "\nPreparing data may replace existing datasets "
                    "and tokenizer files."
                )

                print(
                    "Existing models may require retraining if "
                    "the tokenizer changes."
                )

                confirmation = input(
                    "Continue? (y/n): "
                ).strip().lower()

                if confirmation == "y":
                    prepare_data()

            elif choice == "2":
                if confirm_training():
                    train_model("character")

            elif choice == "3":
                if confirm_training():
                    train_model("bpe")

            elif choice == "4":
                if confirm_training():
                    train_models()

            elif choice == "5":
                compare_generation()

            elif choice == "6":
                evaluate_experiment()

            elif choice == "7":
                if confirm_training():
                    run_experiment()

            elif choice == "8":
                show_status()

            elif choice == "0":
                print("\nExiting Once Upon a Token.")
                break

            else:
                print("\nInvalid selection. Please try again.")

        except FileNotFoundError as error:
            print(f"\nRequired file not found: {error}")
            print("Verify project status and preparation steps.")

        except Exception as error:
            print(f"\nOperation failed: {error}")


def main():
    """Parse command-line arguments and execute the requested operation."""

    parser = argparse.ArgumentParser(
        description="Once Upon a Token - Mini-GPT Experiments"
    )

    parser.add_argument(
        "action",
        nargs="?",
        default="menu",
        choices=[
            "menu",
            "prepare",
            "train-character",
            "train-bpe",
            "train",
            "generate",
            "evaluate",
            "all",
            "status"
        ],
        help="Select the project operation to execute."
    )

    args = parser.parse_args()

    actions = {
        "menu": interactive_menu,
        "prepare": prepare_data,
        "train-character": lambda: train_model("character"),
        "train-bpe": lambda: train_model("bpe"),
        "train": train_models,
        "generate": compare_generation,
        "evaluate": evaluate_experiment,
        "all": run_experiment,
        "status": show_status
    }

    actions[args.action]()


if __name__ == "__main__":
    main()