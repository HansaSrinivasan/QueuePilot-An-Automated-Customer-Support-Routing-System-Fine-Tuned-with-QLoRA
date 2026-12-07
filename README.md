# QueuePilot: An Automated Customer Support Routing System Fine-Tuned with QLoRA

Fine-tuning **Qwen2.5-1.5B-Instruct** with 4-bit QLoRA (`NF4`) to classify incoming customer support queries into strict, schema-valid JSON (`intent`, `urgency`, `department`, `sentiment`) for automated ticket routing on consumer GPU hardware.

---

## Table of Contents

- [Problem and Real-World Impact](#problem-and-real-world-impact)
- [Architecture](#architecture)
- [Workflow](#workflow)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Setup and Usage](#setup-and-usage)
- [Tech Stack](#tech-stack)
- [Limitations and Next Steps](#limitations-and-next-steps)

---

## Problem and Real-World Impact

Customer support platforms across banking, e-commerce, SaaS, and telecom face a core operational bottleneck: incoming messages must be triaged and routed to the right team or workflow (refunds, billing disputes, account issues, shipping delays) before an agent or downstream automation can act on them.

Relying on oversized general-purpose LLMs for high-volume ticket triage introduces unnecessary latency, infrastructure overhead, and per-request API dependencies for what is fundamentally a structured, domain-specific classification task.

**QueuePilot** demonstrates a lightweight production pattern: specializing a compact `1.5B` open-weight instruction model via **QLoRA** so that it runs locally on a single consumer-grade GPU while emitting deterministic, schema-valid JSON payloads directly consumable by automated routing queues.

---

## Architecture

The system adapts a frozen 4-bit quantized causal language model with lightweight Low-Rank Adaptation (`LoRA`) modules to map raw customer support text into a four-field JSON object.

                      ┌─────────────────────────────┐
                      │   Customer support query    │
                      │   (raw natural language)    │
                      └──────────────┬──────────────┘
                                     │
                                     ▼
                 ┌──────────────────────────────────────┐
                 │   Qwen2.5-1.5B-Instruct (base)       │
                 │   loaded in 4-bit (NF4, bnb)         │
                 │                                      │
                 │   + LoRA adapters on attention       │
                 │     and MLP projection layers        │
                 │     (q/k/v/o_proj, gate/up/down_proj)│
                 │     r=16, alpha=32                   │
                 └───────────────────┬──────────────────┘
                                     │
                                     ▼
                      ┌────────────────────────────┐
                      │  Structured JSON output    │
                      │  {intent, urgency,         │
                      │   department, sentiment}   │
                      └──────────────┬─────────────┘
                                     │
                                     ▼
                  ┌─────────────────────────────────────┐
                  │  Downstream routing / ticketing     │
                  │  system (billing, support, orders,  │
                  │  shipping, account, marketing)      │
                  └─────────────────────────────────────┘


**Why this configuration:**

- **4-bit NF4 Quantization (QLoRA):** Keeps the full `1.5B`-parameter base model within the VRAM budget of a single 16 GB T4-class GPU without multi-GPU sharding.
- **Targeted LoRA Adapters (`r=16, alpha=32`):** Trains ~18.5M adapter parameters (~1.18% of total parameters) across both attention (`q/k/v/o_proj`) and MLP (`gate/up/down_proj`) projections, keeping adapter checkpoints compact and modular.
- **Instruction-Formatted Supervised Fine-Tuning (SFT):** Enforces a consistent output contract so downstream services can parse responses directly via `json.loads()` without fragile post-processing.

---

## Workflow

The pipeline is structured into four modular stages:

**1. Dataset Preparation (`intent-classification/data/prepare_dataset.py`)**  
Loads the public Bitext customer support dataset (which provides ground-truth `intent` labels across 27 support categories) and enriches each record with `urgency`, `sentiment`, and taxonomy-mapped `department` labels using deterministic local rules (`--skip_synthetic`) so the pipeline runs completely offline with zero external API keys.

**2. Instruction Formatting & Splitting (`intent-classification/data/format_for_training.py`)**  
Formats each labeled record into an instruction-tuning prompt template and generates a stratified 85/15 train/test split (`2,125` training examples and `375` held-out test examples).


**3. QLoRA Fine-Tuning (`intent-classification/training/train_qlora.py`)**  
Loads `Qwen/Qwen2.5-1.5B-Instruct` in 4-bit `NF4` precision via `bitsandbytes`, attaches `PEFT` LoRA adapters, and fine-tunes for 3 epochs using `transformers.Trainer` on a 16 GB T4 GPU environment.

**4. Evaluation & Latency Benchmarking (`intent-classification/evaluation/evaluate.py`, `benchmark_latency.py`)**  
Evaluates held-out test predictions using regex + JSON schema validation, per-field `macro-F1` scores (`scikit-learn`), confusion matrix visualization (`Matplotlib`), and local inference latency profiling.

---

## Results

Fine-tuning ran for 3 epochs across `2,125` training examples (`375` held out for evaluation). Training loss converged from `2.35` at the first logging step down to `0.19` by the end of epoch 3.

Evaluation on the `375`-example held-out test set:

| Field | Macro-F1 |
|---|---|
| Intent | 0.995 |
| Urgency | 1.000 |
| Department | 0.998 |
| Sentiment | 1.000 |

- **JSON Output Validity:** **100%** (`375 / 375` responses parsed cleanly as valid JSON matching the target four-key schema).

![Confusion matrix for intent classification](intent-classification/evaluation/results/confusion_matrix.png)

**Interpreting the Evaluation Metrics:**  
The `intent` field (`0.995` macro-F1 across 27 classes) is evaluated directly against human-curated ground-truth labels from the Bitext dataset, with only a single misclassification (`place_order` predicted as `get_refund` once) across the entire test split. The `urgency` and `sentiment` labels were generated via deterministic lexical rules to keep training self-contained and reproducible offline, explaining their `1.000` macro-F1 scores.

---

## Repository Structure


```
qlora-llm-fine-tuning/
├── README.md
├── requirements.txt
├── intent-classification/
   ├── data/
   │   ├── prepare_dataset.py          # dataset loading and labeling
   │   └── format_for_training.py      # instruction formatting, train/test split
   ├── training/
   │   └── train_qlora.py              # QLoRA fine-tuning script
   └── evaluation/
       ├── evaluate.py                 # F1, JSON validity, confusion matrix
       ├── benchmark_latency.py        # latency/cost comparison vs GPT-4
       └── results/
           ├── confusion_matrix.png
```

---

## Setup and Usage

```bash
# Clone the repository
git clone [https://github.com/HansaSrinivasan/QueuePilot-An-Automated-Customer-Support-Routing-System-Fine-Tuned-with-QLoRA.git](https://github.com/HansaSrinivasan/QueuePilot-An-Automated-Customer-Support-Routing-System-Fine-Tuned-with-QLoRA.git)
cd QueuePilot-An-Automated-Customer-Support-Routing-System-Fine-Tuned-with-QLoRA

# Install dependencies
pip install -r requirements.txt

# 1. Prepare and label the dataset locally
python intent-classification/data/prepare_dataset.py --n_samples 2500 --skip_synthetic
python intent-classification/data/format_for_training.py

# 2. Run QLoRA fine-tuning
python intent-classification/training/train_qlora.py

# 3. Evaluate on the held-out test set
python intent-classification/evaluation/evaluate.py \
    --adapter_dir outputs/qwen2.5-1.5b-intent-qlora \
    --test_file data/test.jsonl

# 4. Measure local inference latency
python intent-classification/evaluation/benchmark_latency.py \
    --adapter_dir outputs/qwen2.5-1.5b-intent-qlora \
    --test_file data/test.jsonl \
    --skip_gpt4


## Tech Stack

| Component | Choice |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct |
| Fine-tuning method | QLoRA (4-bit NF4 quantization + LoRA adapters) |
| Training framework | `transformers.Trainer` |
| Supporting libraries | `peft`, `bitsandbytes`, `accelerate`, `datasets` |
| Dataset | Bitext customer support dataset (public) |
| Hardware | Single 16 GB T4-class consumer/cloud GPU |

---