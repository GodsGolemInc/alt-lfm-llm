# alt-lfm-llm

Minimal PyTorch implementation inspired by Liquid Foundation Models (LFM). This repo focuses on a compact hybrid stack (gated depthwise conv + GQA attention) with simple training and sampling utilities for experiments.

## Quick Start

Install dependencies (PyTorch + pytest in dev):

```bash
python -m pip install -e .
```

Train a tiny model on a UTF-8 text file:

```bash
python -m lfm.cli --text data.txt --epochs 1 --batch-size 4 --seq-len 32 --max-steps 50 --save checkpoint.pt
```

Resume training:

```bash
python -m lfm.cli --text data.txt --resume checkpoint.pt --max-steps 50 --save checkpoint.pt
```

Sample tokens from Python:

```python
import torch
from lfm import ModelConfig, LFMForCausalLM

config = ModelConfig(vocab_size=256, hidden_dim=64, num_layers=2, num_heads=4, num_kv_groups=2, ffn_dim=128)
model = LFMForCausalLM(config)
start = torch.zeros(1, 8, dtype=torch.long)
output = model.generate(start, max_new_tokens=16, temperature=1.0, top_k=32)
```

## Testing

Run tests with full coverage:

```bash
PYTHONPATH=src python -m pytest --cov=lfm --cov-report=term-missing --cov-fail-under=100
```
