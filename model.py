"""
Once Upon a Token

Implements a decoder-only GPT language model for
character-level and BPE tokenization experiments.

The transformer architecture is shared across both
experiments to maintain consistent model configurations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    CONTEXT_LENGTH,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    DROPOUT
)


class TransformerBlock(nn.Module):
    """Decoder block containing causal attention and a feed-forward network."""

    def __init__(self):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=EMBEDDING_DIM,
            num_heads=NUM_HEADS,
            dropout=DROPOUT,
            batch_first=True
        )

        self.feed_forward = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 4 * EMBEDDING_DIM),
            nn.GELU(),
            nn.Linear(4 * EMBEDDING_DIM, EMBEDDING_DIM),
            nn.Dropout(DROPOUT)
        )

        self.norm1 = nn.LayerNorm(EMBEDDING_DIM)
        self.norm2 = nn.LayerNorm(EMBEDDING_DIM)
        self.dropout = nn.Dropout(DROPOUT)

        # Prevent attention to future tokens.
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(
                    CONTEXT_LENGTH,
                    CONTEXT_LENGTH,
                    dtype=torch.bool
                ),
                diagonal=1
            )
        )

    def forward(self, x):
        """Apply causal attention and feed-forward transformations."""

        sequence_length = x.size(1)

        normalized = self.norm1(x)

        attention_output, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=self.causal_mask[
                :sequence_length, :sequence_length
            ],
            need_weights=False
        )

        # Residual connections preserve information between layers.
        x = x + self.dropout(attention_output)
        x = x + self.feed_forward(self.norm2(x))

        return x


class MiniGPT(nn.Module):
    """Autoregressive transformer language model."""

    def __init__(self, vocab_size):
        super().__init__()

        self.vocab_size = vocab_size

        self.token_embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_DIM
        )

        self.position_embedding = nn.Embedding(
            CONTEXT_LENGTH,
            EMBEDDING_DIM
        )

        self.blocks = nn.Sequential(
            *[
                TransformerBlock()
                for _ in range(NUM_LAYERS)
            ]
        )

        self.final_norm = nn.LayerNorm(EMBEDDING_DIM)

        self.output_layer = nn.Linear(
            EMBEDDING_DIM,
            vocab_size
        )

    def forward(self, tokens, targets=None):
        """Calculate token predictions and optional training loss."""

        sequence_length = tokens.shape(1)

        if sequence_length > CONTEXT_LENGTH:
            raise ValueError(
                "Input exceeds the configured context length."
            )

        positions = torch.arange(
            sequence_length,
            device=tokens.device
        )

        # Combine token identity with sequence position.
        x = (
            self.token_embedding(tokens)
            + self.position_embedding(positions)
        )

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.output_layer(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1)
            )

        return logits, loss

    def parameter_count(self):
        """Return the total number of trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


def test_model():
    """Verify model dimensions and next-token loss calculation."""

    from config import (
        DEVICE,
        RANDOM_SEED,
        CPU_THREADS,
        BATCH_SIZE,
        BPE_VOCAB_SIZE
    )

    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(CPU_THREADS)

    # Verify model functionality using the experimental vocabulary sizes.
    vocabularies = {
        "Character": 76,
        "BPE": BPE_VOCAB_SIZE
    }

    for name, vocab_size in vocabularies.items():

        model = MiniGPT(vocab_size).to(DEVICE)

        inputs = torch.randint(
            0,
            vocab_size,
            (BATCH_SIZE, CONTEXT_LENGTH + 1),
            device=DEVICE
        )

        # Shift targets by one position for next-token prediction.
        tokens = inputs[:, :-1]
        targets = inputs[:, 1:]

        logits, loss = model(tokens, targets)

        print(f"\n{'=' * 50}")
        print(f"{name} Mini-GPT")
        print("=" * 50)

        print(f"Vocabulary size: {vocab_size:,}")
        print(f"Model parameters: {model.parameter_count():,}")
        print(f"Input shape: {tokens.shape}")
        print(f"Output shape: {logits.shape}")
        print(f"Initial loss: {loss.item():.4f}")

        # Verify that gradients can propagate through the model.
        loss.backward()

        print("Backward pass: Successful")


if __name__ == "__main__":
    test_model()