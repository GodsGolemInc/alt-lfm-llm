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

Sample from a checkpoint:

```bash
python -m lfm.sample --checkpoint checkpoint.pt --prompt "Hello" --max-new-tokens 32 --temperature 1.0 --top-k 32
```

Stream tokens to stdout and write output to a file:

```bash
python -m lfm.sample --checkpoint checkpoint.pt --prompt "Hello" --stream --output output.txt --seed 1234
```

Inspect a checkpoint:

```bash
python -m lfm.inspect --checkpoint checkpoint.pt
```

Inspect or validate a config:

```bash
python -m lfm.config_cli --config config.json
python -m lfm.config_cli --config config.json --validate
```

Migrate a checkpoint to the latest format:

```bash
python -m lfm.migrate --input old.pt --output new.pt
```

Tokenize a text file into a cached tensor:

```bash
python -m lfm.dataset_cli --text data.txt --output data.pt
```

Train from cached tensors:

```bash
python -m lfm.train_cli --data data.pt --epochs 1 --batch-size 4 --seq-len 32 --max-steps 50 --save checkpoint.pt --log-every 10 --grad-clip 1.0
```

Evaluate a checkpoint on cached data:

```bash
python -m lfm.evaluate --data data.pt --checkpoint checkpoint.pt --seq-len 32 --dump-losses losses.txt
```

Log training metrics to JSONL:

```bash
python -m lfm.train_cli --data data.pt --max-steps 10 --metrics runs/train.jsonl --run-id exp1
```

Summarize a metrics log:

```bash
python -m lfm.report --log runs/train.jsonl --bucket 10 --run-id exp1
python -m lfm.report --log runs/train.jsonl --bucket 10
python -m lfm.report --log runs/train.jsonl --json
python -m lfm.report --log runs/train.jsonl --json --output runs/summary.json
python -m lfm.report --log runs/train.jsonl --csv --output runs/summary.csv
python -m lfm.report --log runs/train.jsonl --bucket 10 --csv --output runs/summary.csv
```

Prune a metrics log:

```bash
python -m lfm.clean --log runs/train.jsonl --output runs/trimmed.jsonl --keep 100 --range 50:200 --run-id exp1 --sample-every 5 --prune
```

Example script:

```bash
python examples/train_cached.py
```

Save and reuse a config:

```python
from lfm import ModelConfig

config = ModelConfig(hidden_dim=64, num_layers=2)
config.save_json("config.json")
loaded = ModelConfig.load_json("config.json")
```

## Testing

Run tests with full coverage:

```bash
PYTHONPATH=src python -m pytest --cov=lfm --cov-report=term-missing --cov-fail-under=100
```
