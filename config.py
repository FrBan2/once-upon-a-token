# Once Upon a Token
# Central configuration for Mini-GPT experiments

import torch

# Reproducibility
RANDOM_SEED = 42

# Computing environment
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CPU_THREADS = 2

# Model architecture
CONTEXT_LENGTH = 64
EMBEDDING_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2
DROPOUT = 0.1

# Training parameters
BATCH_SIZE = 4
LEARNING_RATE = 0.001
MAX_ITERS = 20000
EVAL_INTERVAL = 250
EVAL_ITERS = 10

# Tokenizer configuration
BPE_VOCAB_SIZE = 512

# Dataset configuration
DATASET_NAME = "roneneldan/TinyStories"
TRAIN_STORIES = 1000
VAL_STORIES = 100

# Project directories
DATA_DIR = "data"
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"
PLOTS_DIR = "plots"