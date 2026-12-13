# Once Upon a Token
## Building and Experimenting with a Mini-GPT

**Author:** Francesca Bannister  
**Course:** 705.743 – Creating AI-Enabled Systems  
**Project Type:** Individual Final Project

## Project Overview

Once Upon a Token is a small-scale GPT-style language model designed to generate short stories while investigating the impact of different tokenization methods on language model performance.

The project compares two implementations:

- Character-level Mini-GPT (baseline)
- Byte-level Byte Pair Encoding (BPE) Mini-GPT (modified implementation)

Both models use the same core transformer architecture, source dataset, and training hyperparameters. The primary experimental variable is the tokenization method. The objective is not to develop a production-quality language model but to evaluate the trade-offs between tokenization efficiency, model complexity, training performance, prediction accuracy, and text generation.

## System Requirements

The project was developed and tested using the following environment:

| Component | Specification |
|---|---|
| Operating System | Windows |
| Python | 3.11.9 |
| Processor | Intel Core i3-5005U @ 2.00 GHz |
| Physical CPU Cores | 2 |
| Logical Processors | 4 |
| RAM | 7.91 GB |
| Graphics | Intel HD Graphics 5500 |
| Training Device | CPU |
| Development Environment | Visual Studio Code |

CUDA-enabled GPU acceleration is optional. The application automatically selects CUDA when available and otherwise uses the CPU. An internet connection is required for the initial dataset download.

## Installation

Open a terminal in the project root directory. Install the required Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

The requirements file contains the package versions used during development and testing. The original experiments were conducted using the CPU build of PyTorch 2.14.1. Installation of a compatible PyTorch build may vary depending on the operating system and available hardware. A Python virtual environment is optional but can be used to isolate project dependencies. Installation on a clean system has not been independently verified.

## Quick Start

Launch the interactive application:

```powershell
python main.py
```

The application provides the following menu:

```text
============================================================
ONCE UPON A TOKEN
Mini-GPT Tokenization Experiments
============================================================
1. Prepare dataset and train tokenizers
2. Train character Mini-GPT
3. Train BPE Mini-GPT
4. Train both models
5. Generate and compare stories
6. Evaluate results and generate graphs
7. Run complete experiment
8. Show project status
0. Exit
```

For a new installation, option 7 executes the complete experimental pipeline. If trained checkpoints and experimental results are already available, options 5 and 6 allow inference and evaluation without retraining. Option 8 displays the current configuration and availability of required project artifacts.

## Command-Line Usage

Individual operations can also be executed directly through command-line arguments.

| Command | Description |
|---|---|
| `python main.py` | Launch interactive menu |
| `python main.py prepare` | Download data and train tokenizers |
| `python main.py train-character` | Train character-level model |
| `python main.py train-bpe` | Train BPE model |
| `python main.py train` | Train both models |
| `python main.py generate` | Generate and compare stories |
| `python main.py evaluate` | Generate experimental analysis and plots |
| `python main.py status` | Display project status |
| `python main.py all` | Execute the complete experiment |

Preparation and training operations may replace existing project artifacts. Back up existing checkpoints, tokenizers, and experimental results before starting a new experiment. Direct command-line operations execute without confirmation. Regenerate story samples after retraining before evaluating the results.

## Project Structure

| File or Directory | Purpose |
|---|---|
| `main.py` | Central application interface |
| `config.py` | Shared model and experimental configuration |
| `dataset.py` | Dataset retrieval and preparation |
| `tokenizer.py` | Character-level and BPE tokenization |
| `model.py` | Shared decoder-only transformer architecture |
| `train.py` | Model training, validation, and metric collection |
| `generate.py` | Autoregressive story generation and inference benchmarking |
| `evaluate.py` | Experimental analysis and visualization |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |
| `data/` | Training data, validation data, and tokenizers |
| `checkpoints/` | Trained model weights |
| `results/` | Experimental metrics and generated text |
| `plots/` | Experimental visualizations |
| `experiments/` | Archived experimental runs |

## Dataset

The project uses the TinyStories dataset developed by Ronen Eldan and Yuanzhi Li. TinyStories contains short synthetic stories written using relatively simple English vocabulary and sentence structures. This makes it suitable for investigating language model behavior with limited computational resources.

A subset of the dataset was selected for the experiments.

| Metric | Training | Validation |
|---|---:|---:|
| Dataset Records | 1,000 | 100 |
| Characters | 943,638 | 69,909 |
| Words | 183,801 | 13,787 |

The dataset is retrieved through Hugging Face using streaming to avoid downloading the complete dataset. Both tokenizers are trained exclusively on the training data. The validation data is maintained separately to evaluate performance on text not used for training.

Dataset: https://huggingface.co/datasets/roneneldan/TinyStories

## Model Architecture

Both implementations use a shared decoder-only transformer architecture containing:

- Learned token embeddings
- Learned positional embeddings
- Masked multi-head self-attention
- Feed-forward neural networks
- GELU activation functions
- Residual connections
- Layer normalization
- Dropout
- Linear output prediction layer

The models are trained using next-token prediction, cross-entropy loss, and the AdamW optimizer. The vocabulary size determines the dimensions of the token embedding and output prediction layers. Consequently, the BPE model contains more trainable parameters than the character-level model despite sharing the same core transformer architecture.

## Experimental Configuration

Experimental parameters are maintained centrally in `config.py`.

| Parameter | Value |
|---|---:|
| Random Seed | 42 |
| Batch Size | 4 |
| Context Length | 64 |
| Embedding Dimensions | 64 |
| Attention Heads | 4 |
| Transformer Layers | 2 |
| Dropout | 0.1 |
| Learning Rate | 0.001 |
| CPU Threads | 2 |
| BPE Vocabulary Size | 512 |
| Training Iterations | 20,000 |
| Evaluation Interval | 250 |
| Evaluation Batches per Split | 10 |

Three training levels were investigated:

- 100 iterations: preliminary functionality and performance testing (evaluation interval: 20).
- 5,000 iterations: intermediate training experiment (evaluation interval: 100).
- 20,000 iterations: extended training experiment (evaluation interval: 250).

Each experiment trained the models from newly initialized weights. The extended experiment represents the primary comparison. To reproduce the earlier training levels, adjust `MAX_ITERS` and `EVAL_INTERVAL` in `config.py`, and preserve each run's artifacts before starting another run.

## Experimental Metrics

The training and evaluation pipelines collect the following measurements:

- Vocabulary size
- Dataset token count
- Characters per token
- Trainable parameter count
- Training time
- Training throughput
- Training cross-entropy loss
- Validation cross-entropy loss
- Estimated bits per character (BPC)
- Generation time
- Generation token count
- Generation throughput

Raw cross-entropy losses are not directly comparable between tokenizers because the models predict different token units. Estimated bits per character is therefore included as a normalized performance metric.

## Story Generation

Both trained models are evaluated using the following prompts:

- Once upon a time
- There was a little princess
- One day, a little dragon

Generation settings:

| Parameter | Value |
|---|---:|
| Target Generated Characters | 300 |
| Temperature | 0.8 |
| Top-k Sampling | 20 |
| Random Seed | 42 |

A character-based output target is used instead of a fixed token count to support comparisons between models generating similar amounts of text. Generated outputs may slightly exceed the target character count when the final BPE token contains multiple characters. Generated stories are retained without manual spelling or grammar corrections.

## Output Files

### Model Checkpoints

- `checkpoints/character_model.pt`
- `checkpoints/bpe_model.pt`

These files contain trained model weights and associated architecture configuration.

### Experimental Results

- `results/character_metrics.csv`
- `results/bpe_metrics.csv`
- `results/generation_results.csv`
- `results/experiment_summary.csv`

The training metrics files contain recorded measurements throughout training. The generation results file contains generated text and inference performance measurements. The experiment summary consolidates comparative findings.

### Experimental Visualizations

The evaluation script generates the following figures in `plots/` at 300 DPI:

| Figure | Description |
|---|---|
| `01_validation_bpc.png` | Normalized validation loss convergence |
| `02_training_validation_loss.png` | Training and validation loss curves |
| `03_dataset_tokens.png` | Dataset tokenization efficiency |
| `04_model_parameters.png` | Trainable model parameter comparison |
| `05_training_time.png` | Training duration comparison |
| `06_training_text_throughput.png` | Estimated underlying text processing throughput |
| `07_generation_speed.png` | Text generation throughput |

Run the evaluation independently using:

```powershell
python main.py evaluate
```

The dataset and tokenizers used during evaluation must correspond to the experimental results being analyzed.

## Primary Experimental Findings

The extended 20,000-iteration experiment produced the following results:

| Metric | Character GPT | BPE GPT |
|---|---:|---:|
| Vocabulary Size | 76 | 512 |
| Training Dataset Tokens | 943,638 | 410,238 |
| Characters per Token | 1.00 | 2.30 |
| Trainable Parameters | 113,996 | 170,240 |
| Final Validation BPC | 1.8795 | 1.4499 |
| Average Generation Characters/sec | 100.25 | 350.65 |

The BPE implementation demonstrated:

- A 56.53% reduction in dataset token count.
- A 49.34% increase in trainable model parameters.
- A 15.57% increase in training time under an equal-token training budget.
- A 22.86% reduction in estimated validation bits per character.
- Approximately 3.50 times the average text generation throughput.
- A 59.56% reduction in generated tokens for comparable output lengths.

The results demonstrate a trade-off between vocabulary-related model complexity and tokenization efficiency. Although BPE increased model size and training time for an equal number of training tokens, it represented more underlying text per token and generated comparable amounts of text more efficiently.

## Limitations

The experiments were conducted using a small dataset subset, limited CPU resources, a short context window, and a small transformer architecture.

Both models received the same number of training iterations and target tokens. However, BPE tokens represent more characters on average, meaning that the underlying amounts of text processed during training were not equivalent.

Bits per character was estimated using sampled cross-entropy loss and the overall dataset token-to-character ratio.

Text generation was evaluated using three prompts and a single sampling seed. Qualitative observations therefore should not be interpreted as comprehensive measures of language generation accuracy. A fixed top-k setting also represents different fractions of each model's vocabulary.

Training and inference performance may also be influenced by background processes, hardware availability, and system power management. Exact timings and numerical results may vary across environments.

Neither implementation consistently generates fully coherent stories. The primary purpose of the project is to evaluate the effects of tokenization rather than produce a production-ready language model.

The current model checkpoints support inference but do not preserve optimizer state for exact training continuation.

## References

Eldan, R., & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*  
https://arxiv.org/abs/2305.07759

Vaswani, A., et al. (2017). *Attention Is All You Need.*  
https://arxiv.org/abs/1706.03762

Sennrich, R., Haddow, B., & Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units.*  
https://arxiv.org/abs/1508.07909

PyTorch Documentation:  
https://pytorch.org/docs/

Hugging Face Tokenizers Documentation:  
https://huggingface.co/docs/tokenizers/

Hugging Face Datasets Documentation:  
https://huggingface.co/docs/datasets/
