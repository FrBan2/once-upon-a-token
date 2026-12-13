"""
Once Upon a Token

Implements character-level and byte-level BPE tokenizers
for comparative Mini-GPT experiments.

Both implementations provide a consistent interface for
training, encoding, decoding, and persistence.
"""

import json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers
from tokenizers import pre_tokenizers, decoders

from config import BPE_VOCAB_SIZE, DATA_DIR


class CharacterTokenizer:
    """Character-level tokenizer with an explicit unknown token."""

    def __init__(self):
        self.stoi = {}
        self.itos = {}

    @property
    def vocab_size(self):
        return len(self.stoi)

    def train(self, text):
        """Construct a vocabulary from unique training characters."""

        characters = sorted(set(text))
        vocabulary = ["<UNK>"] + characters

        self.stoi = {
            char: idx for idx, char in enumerate(vocabulary)
        }

        self.itos = {
            idx: char for char, idx in self.stoi.items()
        }

    def encode(self, text):
        """Convert characters into integer token IDs."""

        return [
            self.stoi.get(char, self.stoi["<UNK>"])
            for char in text
        ]

    def decode(self, tokens):
        """Convert integer token IDs back into text."""

        return "".join(self.itos[token] for token in tokens)

    def save(self, path):
        """Save the character vocabulary as a JSON file."""

        Path(path).write_text(
            json.dumps(self.stoi, ensure_ascii=False, indent=4),
            encoding="utf-8"
        )

    def load(self, path):
        """Restore the character vocabulary from a JSON file."""

        self.stoi = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        self.itos = {
            idx: char for char, idx in self.stoi.items()
        }


class BPETokenizer:
    """Byte-level BPE tokenizer for subword segmentation."""

    def __init__(self, vocab_size=BPE_VOCAB_SIZE):
        self.target_vocab_size = vocab_size

        self.tokenizer = Tokenizer(
            models.BPE(unk_token="<UNK>")
        )

        self.tokenizer.pre_tokenizer = (
            pre_tokenizers.ByteLevel(
                add_prefix_space=False
            )
        )

        self.tokenizer.decoder = decoders.ByteLevel()

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def train(self, text):
        """Learn frequent token merges from training text."""

        trainer = trainers.BpeTrainer(
            vocab_size=self.target_vocab_size,
            min_frequency=2,
            special_tokens=["<UNK>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )

        self.tokenizer.train_from_iterator(
            [text],
            trainer=trainer
        )

    def encode(self, text):
        """Convert text into subword token IDs."""

        return self.tokenizer.encode(text).ids

    def decode(self, tokens):
        """Convert subword token IDs back into text."""

        return self.tokenizer.decode(
            tokens,
            skip_special_tokens=False
        )

    def save(self, path):
        """Save the tokenizer vocabulary and merge rules."""

        self.tokenizer.save(str(path))

    def load(self, path):
        """Restore a previously trained BPE tokenizer."""

        self.tokenizer = Tokenizer.from_file(str(path))


def compare_tokenizers():
    """Evaluate tokenization efficiency on shared training data."""

    data_path = Path(DATA_DIR)

    text = (data_path / "train.txt").read_text(
        encoding="utf-8"
    )

    sample = "Once upon a time, there was a little princess."

    tokenizer_instances = {
        "Character": CharacterTokenizer(),
        "BPE": BPETokenizer()
    }
    for name, tokenizer in tokenizers.items():

        print(f"\n{'=' * 50}")
        print(f"{name} Tokenizer")
        print("=" * 50)

        tokenizer.train(text)

        encoded = tokenizer.encode(text)
        sample_tokens = tokenizer.encode(sample)

        tokenizer.save(
            data_path / f"{name.lower()}_tokenizer.json"
        )

        print(f"Vocabulary size: {tokenizer.vocab_size:,}")
        print(f"Dataset characters: {len(text):,}")
        print(f"Dataset tokens: {len(encoded):,}")

        print(
            f"Characters per token: "
            f"{len(text) / len(encoded):.2f}"
        )

        print(f"\nSample text: {sample}")
        print(f"Sample token IDs: {sample_tokens}")
        print(f"Sample token count: {len(sample_tokens)}")

        decoded = tokenizer.decode(sample_tokens)

        print(f"Decoded text: {decoded}")
        print(f"Round-trip successful: {decoded == sample}")


if __name__ == "__main__":
    compare_tokenizers()