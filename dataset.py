"""
Once Upon a Token

Downloads and prepares the TinyStories dataset for
character-level and BPE tokenization experiments.
"""

from pathlib import Path
from datasets import load_dataset

from config import (
    DATASET_NAME,
    DATA_DIR,
    TRAIN_STORIES,
    VAL_STORIES
)


def download_split(split, num_stories, output_file):
    """Download a subset of stories and save them as a text file."""

    print(f"Downloading {split} dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        split=split,
        streaming=True
    )

    stories = []

    for item in dataset.take(num_stories):
        stories.append(item["text"].strip())

    # Separate individual stories while preserving text structure.
    text = "\n\n".join(stories)

    output_file.write_text(text, encoding="utf-8")

    print(f"Stories: {len(stories):,}")
    print(f"Characters: {len(text):,}")
    print(f"Words: {len(text.split()):,}")
    print(f"Saved to: {output_file}\n")


def prepare_dataset():
    """Prepare independent training and validation datasets."""

    data_path = Path(DATA_DIR)
    data_path.mkdir(parents=True, exist_ok=True)

    download_split(
        "train",
        TRAIN_STORIES,
        data_path / "train.txt"
    )

    download_split(
        "validation",
        VAL_STORIES,
        data_path / "val.txt"
    )


if __name__ == "__main__":
    prepare_dataset()