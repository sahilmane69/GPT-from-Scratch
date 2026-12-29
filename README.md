# GPT from Scratch

A character-level GPT language model built from scratch using PyTorch and trained on Tiny Shakespeare in a Kaggle notebook. This project explores how decoder-only Transformers learn language through next-token prediction, without pretrained models or external LLM APIs.

![GPT from Scratch — notebook implementation](assets/image.png)

## Features

- Custom character-level tokenizer and next-token training pipeline.
- Bigram language model as a baseline for comparison.
- Causal self-attention with query, key and value projections.
- Multi-head attention, learned positional embeddings, feed-forward networks, residual connections and LayerNorm.
- Autoregressive generation with temperature and top-k sampling.
- Training and validation loss tracking, perplexity evaluation and attention visualization.
- Model checkpoint export for inference.

## Architecture

```text
Input Text
    ↓
Character Tokenizer
    ↓
Token + Position Embeddings
    ↓
Decoder-only Transformer Blocks
    ├── Masked Multi-Head Self-Attention
    ├── Feed-Forward Network
    └── Residual Connections + LayerNorm
    ↓
Language Modeling Head
    ↓
Next-Token Prediction
    ↓
Autoregressive Text Generation
```

The model learns to attend only to the current and previous tokens, preventing information leakage from future positions. It is trained from randomly initialized weights with a cross-entropy objective and the AdamW optimizer.

## Training Results

Both models were evaluated using the same character vocabulary and validation sampling protocol.

| Metric | Bigram | GPT |
| --- | ---: | ---: |
| Parameters | 4,225 | 824,897 |
| Training steps | 500 | 2,000 |
| Validation loss | 2.5479 | **1.7265** |
| Character-level perplexity | 12.7806 | **5.6207** |

The GPT achieved **32.2% lower validation loss** and **56.0% lower character-level perplexity** than the Bigram baseline in this run. The models have different parameter counts and training budgets, so this is an illustrative comparison, not a compute-matched benchmark.

![Bigram and GPT training and validation loss](gpt-from-scratch-results/loss-curves.png)

[Detailed metrics](gpt-from-scratch-results/metrics.json) · [Training history](gpt-from-scratch-results/history.json)

## Attention Visualization

The heatmap shows how a trained attention head distributes attention across character positions. The causal mask ensures that future positions receive zero attention.

![Trained causal self-attention heatmap](gpt-from-scratch-results/attention.png)

## Generated Text

An actual sample generated from the trained GPT with the prompt `KING:`:

```text
KING:
Why, countermy too! what, when the sun
bettermand not sold the fair of him shall firends,
So the field fed the king to the new wrongs
```

The model learns recognizable Shakespeare-like spelling and dialogue patterns, although the generated text is not consistently grammatically correct or coherent.

[View complete Bigram and GPT generation samples](gpt-from-scratch-results/samples.txt)

## Tech Stack

- Python and PyTorch
- Matplotlib
- Kaggle GPU notebooks
- Tiny Shakespeare dataset (65 character tokens)

## Repository Structure

```text
GPT-from-Scratch/
├── assets/
│   └── image.png
├── gpt-from-scratch-results/
│   ├── attention.png
│   ├── gpt.pt
│   ├── history.json
│   ├── loss-curves.png
│   ├── metrics.json
│   ├── samples.txt
│   └── tokenizer.json
└── README.md
```

The repository includes the trained checkpoint, tokenizer, evaluation artifacts and generated text. The implementation was developed in Kaggle; the model class definitions from that notebook are required to reload the checkpoint for inference.

## Learning Outcomes

- Implementing a GPT-style architecture and its training loop from scratch.
- Understanding causal attention, tensor operations and autoregressive language modeling.
- Evaluating language models using cross-entropy and perplexity.
- Comparing a Transformer with a simpler statistical language-model baseline.

## References

- [Andrej Karpathy — Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Tiny Shakespeare dataset](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

## Author

[Sahil Mane](https://github.com/sahilmane69)
