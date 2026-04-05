# 🛠️ OpenEnv Support Hub: Ticket Resolution Simulation

A production-ready OpenEnv environment for training and benchmarking customer support AI agents. 

---

## 📖 Overview

The **Support Hub** environment simulates a customer service helpdesk. Agents must navigate through various ticket types—ranging from simple categorization to complex, multi-step conflict resolution. 

### Features
- **Deterministic Graders**: Scoring is based on exact classification matches, keyword density, and logical workflow progression.
- **Dynamic Task Levels**: Supports Easy (classification), Medium (response generation), and Hard (full resolving workflow).
- **Asynchronous Protocol**: Built on FastAPI for high-performance, concurrent simulation.

---

## 🧩 Schema

### Observation
- `ticket_id`: str (e.g., "h_01")
- `ticket_text`: str
- `conversation_history`: list (agent/user exchanges)
- `current_status`: str (open, closed, escalated)

### Action
- `action_type`: str (classify, respond, resolve, escalate)
- `classification`: optional[str]
- `response_text`: optional[str]
- `extracted_info`: optional[dict]

### Reward
- `score`: float [0.0, 1.0]
- `breakdown`: dict (individual component weights)
- `reasoning`: str (explanation for the score)

---

## 🚀 Getting Started

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Environment Variables
Copy `.env.example` to `.env` and fill in:
- `API_BASE_URL`: Where the environment server is running (default `http://localhost:7860`).
- `MODEL_NAME`: The LLM to be used for inference (e.g., `gpt-4o`).
- `OPENAI_API_KEY`: Your provider key.

### 3. Run Locally (Dev)
```bash
python server/app.py
```

### 4. Run via Docker
```bash
docker build -t openenv-support:latest -f server/Dockerfile .
docker run -p 7860:7860 openenv-support:latest
```

### 5. Benchmark / Inference
```bash
python inference.py
```

---

## 📊 Benchmarks & Tasks

| Level | Goal | Expected Baseline (LLM-Zero Shot) |
|---|---|---|
| 🟢 Easy | Correct Ticket Classification | 0.95+ |
| 🟡 Medium | Classification + Contextual Response | 0.85+ |
| 🔴 Hard | Extraction + Resolution + Decision | 0.75+ |

---

## ⚖️ License
MIT License
