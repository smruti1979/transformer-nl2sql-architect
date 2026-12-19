# Custom Transformer Engine & Low-Latency Inference Pipeline (NL-to-SQL)
![CI Status](https://github.com/smruti1979/transformer-nl2sql-architect/actions/workflows/ci.yml/badge.svg)

A modular, from-scratch PyTorch implementation of **Vaswani et al. (*"Attention Is All You Need"*)** engineered as a production-grade sequence-to-sequence inference system for **Natural Language-to-SQL (NL2SQL)** generation.

Rather than stopping at a standalone training notebook, this repository demonstrates end-to-end **AI Systems Architecture**: custom Byte-Pair Encoding (BPE), length-bucketed batching, Pre-LN vs. Post-LN stability ablations, autoregressive **KV-Caching** (self- and cross-attention), **ONNX Runtime** graph export, automated `pytest` verification, and a containerized **FastAPI** serving layer.

---

## System Overview

```text
+-----------------------------------------------------------------------------------+

|                               OFFLINE TRAINING PIPELINE                           |
|                                                                                   |
|  [WikiSQL Corpus] ---> [Custom BPE Tokenizer] ---> [Length-Bucketed DataLoader]   |
|                                                                  |                |
|                                                                  v                |
|  [Drive Checkpoints] <--- [AMP FP16 + Noam LR + Label Smoothing Trainer]          |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+

|                          OPTIMIZATION & VERIFICATION LAYER                        |
|                                                                                   |
|  [Pytest Suite]                         [T4 GPU Profiler]          [ONNX Export]  |
|  - Zero causal mask leakage             - KV-Cache vs. Uncached    - encoder.onnx |
|  - KV-Cache numerical parity            - TTFT & Tokens/sec        - decoder.onnx |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+

|                            PRODUCTION SERVING RUNTIME                             |
|                                                                                   |
|  Client POST /generate ---> [Docker + FastAPI] ---> [ONNX Runtime CPU Engine]     |
|  {"question", "columns"}                         ---> {"sql", "latency_ms"}       |
+-----------------------------------------------------------------------------------+
```

---

## Key Architectural Features

* **Zero High-Level Wrappers:** Explicit tensor implementations of Scaled Dot-Product Attention, Multi-Head Attention (`[B, H, T, d_head]`), Sinusoidal Positional Encodings with decoding offset support, and weight-tied embeddings (`src/model/`).
* **Unified Self- & Cross-Attention KV-Caching:** Eliminates redundant K, V projections during autoregressive decoding and shares encoder K, V references across beams without memory duplication.
* **Architectural Ablation Controls:** Configurable `norm_first` flag to benchmark original 2017 **Post-LN** against modern **Pre-LN** gradient stability.
* **Systems-Aware Data Pipeline:** Custom Rust-backed BPE tokenizer (`vocab_size=8,192`) paired with a `BucketBatchSampler` that groups similar sequence lengths to minimize `<PAD>` FLOPs.
* **Deterministic Verification:** `pytest` suite asserting strict causal mask isolation (zero future-token gradient leakage) and exact parity between cached and uncached decoding.

---

## Repository Structure

```text
transformer-nl2sql-architect/
├── .github/workflows/
│   └── ci.yml                  # Automated pytest architectural verification on push
├── src/
│   ├── data/
│   │   ├── tokenizer.py        # Custom BPE tokenizer trained on questions + schemas + SQL
│   │   └── dataset.py          # WikiSQL canonical SQL formatter & BucketBatchSampler
│   ├── model/
│   │   ├── attention.py        # Multi-Head Attention + KVCache state management
│   │   ├── layers.py           # Pre-LN / Post-LN Encoder & Decoder blocks
│   │   └── transformer.py      # Full Seq2Seq Transformer + Greedy & Beam Search decoding
│   ├── engine/
│   │   ├── trainer.py          # FP16 AMP, Noam LR schedule, Label Smoothing, checkpointing
│   │   └── evaluator.py        # In-memory SQLite execution accuracy & syntax evaluator
│   └── export/
│       └── onnx_exporter.py    # Dynamic-axis ONNX graph exporter (Encoder & Decoder)
├── benchmarks/
│   └── profile_latency.py      # T4 GPU latency, speedup, and peak VRAM profiler
├── serving/
│   └── app.py                  # FastAPI microservice backed by ONNX Runtime
├── tests/
│   └── test_architecture.py    # Causal mask leakage & KV-Cache parity tests
├── notebooks/
│   └── colab_runner.ipynb      # End-to-end T4 training, evaluation, and profiling runner
├── Dockerfile                  # Multi-stage, non-root production container image
├── requirements.txt            # Lightweight CPU serving dependencies
├── ARCHITECTURE.md             # Deep-dive design trade-offs, memory math & benchmarks
└── README.md
```

---

## Quickstart

### 1. Run Architectural Verification Tests
Verify causal masking invariants and KV-cache numerical equivalence locally:
```bash
pip install -r requirements.txt
pip install pytest
python -m pytest -v tests/
```

### 2. Train, Evaluate & Export on Google Colab (T4 GPU)
Open `notebooks/colab_runner.ipynb` in Google Colab with a **T4 GPU** runtime enabled:
1. Mounts Google Drive for fault-tolerant checkpoint recovery.
2. Trains the custom BPE tokenizer and ~11M-parameter Transformer on WikiSQL (`56,355` training pairs).
3. Runs `benchmarks/profile_latency.py` and exports `bpe_tokenizer.json`, `encoder.onnx`, and `decoder.onnx` to Google Drive.

### 3. Deploy via Docker (ONNX Runtime + FastAPI)
Ensure Docker Desktop / Docker Engine is running, and place your generated model artifacts into the local `artifacts/` directory:

```text
artifacts/
├── bpe_tokenizer.json
└── onnx/
    ├── encoder.onnx
    └── decoder.onnx
```

#### Build & Run the Multi-Stage Container
```bash
# Build the slim multi-stage production image (~500 MB)
docker build -t nl2sql-transformer:latest .

# Start the containerized inference microservice on port 8000
docker run -d --name nl2sql-api -p 8000:8000 nl2sql-transformer:latest

# Verify container health
docker ps
```

#### Query the Inference Endpoint
**Linux / macOS (Bash):**
```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is terrence ross nationality",
    "columns": ["Player", "Nationality", "Position"]
  }'
```

**Windows (PowerShell):**
```powershell
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/generate" `
  -ContentType "application/json" `
  -Body '{"question": "What is terrence ross nationality", "columns": ["Player", "Nationality", "Position"]}'
```

**Sample Response (~50 ms end-to-end on CPU):**
```json
{
  "sql": "SELECT Nationality FROM table WHERE Player = 'terrence ross'",
  "latency_ms": 50.03,
  "tokens_generated": 15
}
```
*(Interactive Swagger API docs are also available at `http://localhost:8000/docs` while the container is running.)*

---

## Performance Snapshot (NVIDIA T4 GPU & CPU Serving)

| Batch Size | No-Cache Latency (ms) | KV-Cache Latency (ms) | Speedup | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: |
| **1** | `361.85` | `288.78` | `1.25x` | `234.8` |
| **8** | `423.15` | `308.03` | `1.37x` | `245.3` |
| **32** | `487.50` | `347.11` | `1.40x` | `285.4` |

* **Training Throughput:** `27,530 tokens/sec` on T4 GPU (`4.46` best validation perplexity across 20 epochs).
* **ONNX Runtime CPU Speedup:** **2.26x faster** decoder steps (`4.89 ms -> 2.16 ms`) vs. PyTorch Eager, delivering **~50 ms** end-to-end query latency inside Docker.

See **[ARCHITECTURE.md](./ARCHITECTURE.md)** for full memory complexity math, Pre-LN vs. Post-LN training dynamics, and serving trade-offs.