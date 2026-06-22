# 📘 Technical Specification: Traditional RAG vs Agentic RAG — CLI Demo

> **Project**: Simplilearn Evaluation Call Demo  
> **Date**: June 16, 2026  
> **Format**: Python CLI programs with step-by-step terminal output  
> **Cost**: $0 (GitHub Copilot Models API + local ChromaDB)

---

## 💡 1. Problem Statement & Solution

**Goal**: Two Python CLI programs that visually demonstrate the difference between Traditional RAG and Agentic RAG through step-by-step terminal output.

- **Traditional RAG**: Retrieves data from Vector Database and passes it to LLM for final output (single-pass pipeline)
- **Agentic RAG**: The Agent receives a goal, consults memory, and plans multi-step actions by invoking retrieval, generation, and tools, driving iteratively toward a complete system response

**Format**: Run from terminal → see each step with colored output → compare results

```bash
python traditional_rag.py "How does self-attention work in transformers?"
python agentic_rag.py "How does self-attention work in transformers?"
```

---

## 🧱 2. Project Structure

```
simplilearn-rag-demo/
├── requirements.txt
├── .gitignore
├── config.py                  # GitHub Copilot model config
├── ingest.py                  # One-time: load docs into vector store
├── traditional_rag.py         # CLI: Traditional RAG pipeline
├── agentic_rag.py             # CLI: Agentic RAG pipeline
├── utils/
│   ├── __init__.py
│   ├── vector_store.py        # ChromaDB operations
│   ├── llm.py                 # GitHub Copilot model wrapper
│   └── display.py             # Colored terminal output helpers
├── documents/                 # Sample AI/ML markdown files
│   ├── transformers.md
│   ├── gradient_descent.md
│   ├── fine_tuning.md
│   └── reinforcement_learning.md
├── venv/                      # Python virtual environment (gitignored)
└── chroma_db/                 # Vector store data (gitignored)
```

---

## 🧩 3. Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| **Language** | Python 3.11 | Simple, readable |
| **LLM** | GitHub Copilot Models API (GPT-4o) | Free with GitHub Copilot subscription |
| **Embeddings** | `text-embedding-3-small` via GitHub Models | Same API, consistent |
| **Vector Store** | ChromaDB (local, file-based) | Zero setup, pip install, persistent |
| **Agent Framework** | Plain Python (no LangGraph) | Simpler to explain in demo |
| **CLI Output** | `rich` library | Beautiful colored step-by-step output |
| **Environment** | Python `venv` | Isolated dependencies, reproducible setup |

---

## 🔄 4. Data Flow Comparison

### Traditional RAG — 3 Steps

```
Step 1: RETRIEVE  → Embed query → Search ChromaDB → Get Top-5 chunks
Step 2: AUGMENT   → Stuff chunks into prompt template
Step 3: GENERATE  → Send to LLM → Return answer
```

### Agentic RAG — 5 Steps (Simplified)

```
Step 1: ANALYZE   → Agent analyzes query complexity, decides strategy
Step 2: RETRIEVE  → Semantic search (same as traditional)
Step 3: EVALUATE  → Grade each chunk: relevant or not? (LLM-as-judge)
Step 4: DECIDE    → If low relevance → Rewrite query & re-retrieve (max 2 loops)
Step 5: GENERATE  → Synthesize answer from only high-quality chunks + verify
```

---

## ⚙️ 5. Configuration

```python
# config.py
import os

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
MODEL_ENDPOINT = "https://models.inference.ai.azure.com"
CHAT_MODEL = "gpt-4o"
EMBEDDING_MODEL = "text-embedding-3-small"

# ChromaDB
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "ai_ml_docs"

# RAG Settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5
```

---

## 🧩 6. Component Design

### 6.1 `ingest.py` — Document Ingestion

**Purpose**: One-time script to chunk documents and store in ChromaDB

```python
"""
Usage: python ingest.py
Output: Chunks documents/* → embeds → stores in ChromaDB
"""

# Steps:
# 1. Read all .md files from documents/
# 2. Split into chunks (500 chars, 50 overlap)
# 3. Generate embeddings via GitHub Models API
# 4. Store in ChromaDB with metadata (source, chunk_index)
```

### 6.2 `traditional_rag.py` — Traditional Pipeline

**Purpose**: Simple retrieve-and-generate, single pass

```
┌─────────────────────────────────────────────────────────────┐
│  $ python traditional_rag.py "What is self-attention?"      │
│                                                             │
│  ╭─ TRADITIONAL RAG ─────────────────────────────────────╮  │
│  │                                                       │  │
│  │  📥 Step 1: RETRIEVE                                  │  │
│  │     Query: "What is self-attention?"                   │  │
│  │     Found 5 chunks (top scores: 0.89, 0.84, 0.71...)  │  │
│  │                                                       │  │
│  │  📝 Step 2: AUGMENT                                   │  │
│  │     Prompt: [system + 5 chunks + query]               │  │
│  │     Token count: ~1200                                │  │
│  │                                                       │  │
│  │  🤖 Step 3: GENERATE                                  │  │
│  │     Answer: "Self-attention is a mechanism..."         │  │
│  │                                                       │  │
│  │  ⏱️  Total time: 2.1s | Chunks used: 5 | Iterations: 1│  │
│  ╰───────────────────────────────────────────────────────╯  │
└─────────────────────────────────────────────────────────────┘
```

### 6.3 `agentic_rag.py` — Agent Pipeline

**Purpose**: Autonomous agent that evaluates, rewrites, and iterates

```
┌──────────────────────────────────────────────────────────────────┐
│  $ python agentic_rag.py "Compare LoRA vs full fine-tuning"      │
│                                                                  │
│  ╭─ AGENTIC RAG ──────────────────────────────────────────────╮  │
│  │                                                            │  │
│  │  🧠 Step 1: ANALYZE QUERY                                  │  │
│  │     Complexity: HIGH (comparison query, multiple concepts)  │  │
│  │     Strategy: Decompose into sub-queries                   │  │
│  │     Sub-queries:                                           │  │
│  │       → "What is LoRA fine-tuning?"                        │  │
│  │       → "What is full fine-tuning?"                        │  │
│  │       → "Trade-offs between LoRA and full fine-tuning"     │  │
│  │                                                            │  │
│  │  📥 Step 2: RETRIEVE (Iteration 1)                         │  │
│  │     Searching for: "What is LoRA fine-tuning?"             │  │
│  │     Found 5 chunks                                         │  │
│  │                                                            │  │
│  │  ✅ Step 3: EVALUATE CHUNKS                                │  │
│  │     Chunk 1: ✅ Relevant (score: 0.9)                      │  │
│  │     Chunk 2: ✅ Relevant (score: 0.85)                     │  │
│  │     Chunk 3: ❌ Not relevant (score: 0.3)                  │  │
│  │     Chunk 4: ❌ Not relevant (score: 0.2)                  │  │
│  │     Chunk 5: ✅ Relevant (score: 0.78)                     │  │
│  │     Result: 3/5 relevant — sufficient, proceeding          │  │
│  │                                                            │  │
│  │  🔄 Step 4: RETRIEVE (sub-query 2)                         │  │
│  │     Searching for: "Trade-offs LoRA vs full fine-tuning"   │  │
│  │     Found 5 chunks → Evaluated → 2/5 relevant             │  │
│  │     ⚠️  Low relevance! Rewriting query...                  │  │
│  │     New query: "advantages disadvantages LoRA compared     │  │
│  │                  to training all model parameters"          │  │
│  │     Re-retrieved → 4/5 relevant ✅                         │  │
│  │                                                            │  │
│  │  🤖 Step 5: GENERATE (with verified chunks only)           │  │
│  │     Using 7 high-quality chunks (filtered from 15 total)   │  │
│  │     Answer: "LoRA and full fine-tuning differ in..."       │  │
│  │                                                            │  │
│  │  ⏱️  Total: 6.3s | Relevant chunks: 7/15 | Iterations: 3  │  │
│  │  📊 Improvement: Filtered out 53% irrelevant context       │  │
│  ╰────────────────────────────────────────────────────────────╯  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🤖 7. Agentic RAG — Agent Logic

```python
# Pseudocode for the agent loop

def agentic_rag(query):
    # Step 1: Analyze
    analysis = llm_analyze(query)  # → complexity, strategy, sub_queries
    
    all_relevant_chunks = []
    
    for sub_query in analysis.sub_queries:
        # Step 2: Retrieve
        chunks = vector_search(sub_query, top_k=5)
        
        # Step 3: Evaluate
        graded = grade_chunks(chunks, sub_query)  # LLM scores each chunk
        relevant = [c for c in graded if c.score > 0.6]
        
        # Step 4: Decide — rewrite if needed (max 1 retry per sub-query)
        if len(relevant) < 2:
            new_query = rewrite_query(sub_query, chunks)
            chunks = vector_search(new_query, top_k=5)
            graded = grade_chunks(chunks, new_query)
            relevant = [c for c in graded if c.score > 0.6]
        
        all_relevant_chunks.extend(relevant)
    
    # Step 5: Generate with only relevant chunks
    answer = generate_answer(query, all_relevant_chunks)
    return answer
```

---

## 🧮 8. Sample Documents

### `documents/transformers.md`

```markdown
# Transformer Architecture

## Self-Attention Mechanism
Self-attention allows each token in a sequence to attend to every other token...
The attention score is computed as: Attention(Q,K,V) = softmax(QK^T / √d_k)V

## Positional Encoding
Since transformers have no inherent notion of order, positional encodings are added...

## Multi-Head Attention
Instead of single attention, multi-head attention runs h parallel attention layers...
```

### `documents/fine_tuning.md`

```markdown
# Fine-Tuning Large Language Models

## Full Fine-Tuning
Updates ALL parameters of the model. Requires significant compute and memory...
Pros: Maximum expressiveness. Cons: Catastrophic forgetting, high cost.

## LoRA (Low-Rank Adaptation)
Freezes original weights, adds small trainable rank-decomposition matrices...
Typically adds only 0.1-1% new parameters. Memory efficient.

## QLoRA
Combines 4-bit quantization with LoRA. Enables fine-tuning 65B models on single GPU...
```

### `documents/gradient_descent.md`

```markdown
# Gradient Descent & Optimization

## Gradient Descent
An iterative optimization algorithm that updates parameters in the direction of
steepest descent of the loss function...

## Learning Rate
Controls the step size. Too large → divergence. Too small → slow convergence...

## Variants
- SGD: Stochastic gradient descent, uses mini-batches
- Adam: Adaptive moment estimation, combines momentum + RMSprop
- AdamW: Adam with decoupled weight decay
```

### `documents/reinforcement_learning.md`

```markdown
# Reinforcement Learning

## Core Concepts
Agent interacts with environment, receives rewards, learns optimal policy...
Key components: State, Action, Reward, Policy, Value Function

## Q-Learning
Model-free algorithm that learns action-value function Q(s,a)...
Off-policy: learns optimal policy regardless of agent's actions

## Policy Gradient
Directly optimizes the policy by computing gradient of expected reward...
On-policy: learns from actions actually taken
```

---

## ⚙️ 9. API Interactions (GitHub Copilot Models)

```python
# utils/llm.py
import openai
from config import GITHUB_TOKEN, MODEL_ENDPOINT, CHAT_MODEL, EMBEDDING_MODEL

client = openai.OpenAI(
    base_url=MODEL_ENDPOINT,
    api_key=GITHUB_TOKEN
)

def chat(messages, temperature=0.3):
    """Send chat completion request to GitHub Models API"""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=temperature
    )
    return response.choices[0].message.content

def embed(texts):
    """Generate embeddings via GitHub Models API"""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )
    return [e.embedding for e in response.data]
```

---

## 🚀 10. Setup & Run Instructions

### Prerequisites

- Python 3.11+ installed
- GitHub Copilot subscription (for Models API access)
- Git (optional, for cloning)

### Step-by-Step Setup

```bash
# 1. Clone & Navigate
git clone <repo>
cd simplilearn-rag-demo

# 2. Create Python Virtual Environment
python -m venv venv

# 3. Activate Virtual Environment
# On Windows (Command Prompt):
venv\Scripts\activate

# On Windows (PowerShell):
venv\Scripts\Activate.ps1

# On macOS/Linux:
source venv/bin/activate

# 4. Verify Virtual Environment is Active
# You should see (venv) prefix in your terminal prompt
python --version   # Should show Python 3.11+
pip --version      # Should point to venv's pip

# 5. Install Dependencies
pip install -r requirements.txt

# 6. Set GitHub Token (Environment Variable)
# On Windows (Command Prompt):
set GITHUB_TOKEN=ghp_your_token_here

# On Windows (PowerShell):
$env:GITHUB_TOKEN="ghp_your_token_here"

# On macOS/Linux:
export GITHUB_TOKEN="ghp_your_token_here"

# 7. Ingest Documents (one-time)
python ingest.py
# Output: "✅ Ingested 4 documents → 47 chunks stored in ChromaDB"

# 8. Run Traditional RAG
python traditional_rag.py "What is self-attention in transformers?"

# 9. Run Agentic RAG (same query)
python agentic_rag.py "What is self-attention in transformers?"

# 10. Try a complex query (where agentic shines)
python agentic_rag.py "Compare LoRA vs full fine-tuning - when should I use each?"

# 11. Deactivate Virtual Environment (when done)
deactivate
```

### Why Virtual Environment?

| Benefit | Explanation |
|---------|-------------|
| **Isolation** | Project dependencies don't conflict with system Python or other projects |
| **Reproducibility** | Anyone can recreate the exact same environment with `requirements.txt` |
| **Clean Uninstall** | Delete the `venv/` folder to completely remove all dependencies |
| **Version Control** | `venv/` is gitignored — only `requirements.txt` is tracked |

### `requirements.txt`

```
openai>=1.30.0
chromadb>=0.5.0
rich>=13.7.0
```

### `.gitignore`

```
# Virtual Environment
venv/
.venv/

# Python
__pycache__/
*.pyc
*.pyo

# Project Data
chroma_db/

# Environment Variables
.env

# IDE
.vscode/
.idea/
```

---

## 📊 11. Demo Comparison Output

### Query: *"What is gradient descent?"* (Simple — both do well)

| Metric | Traditional | Agentic |
|--------|------------|---------|
| Time | 1.8s | 3.2s |
| Steps | 3 | 5 |
| Chunks used | 5 (all) | 3 (filtered) |
| Answer quality | ✅ Good | ✅ Good |
| **Verdict** | Traditional is faster for simple queries | Overkill here |

### Query: *"Compare LoRA, QLoRA, and full fine-tuning for a 7B model"* (Complex)

| Metric | Traditional | Agentic |
|--------|------------|---------|
| Time | 2.1s | 6.5s |
| Steps | 3 | 5 (with 2 retrieval iterations) |
| Chunks used | 5 (random quality) | 7 (all verified relevant) |
| Answer quality | ⚠️ Partial, misses QLoRA | ✅ Comprehensive comparison |
| **Verdict** | Misses concepts in other sections | Decomposes & retrieves iteratively |

---

## 🎬 12. Recommended Demo Script

| Order | Command | What It Shows |
|-------|---------|---------------|
| 1 | `python ingest.py` | Show document ingestion with chunk counts |
| 2 | `python traditional_rag.py "What is gradient descent?"` | Simple query — Traditional works fine |
| 3 | `python agentic_rag.py "What is gradient descent?"` | Same query — Agent also works but more steps (overhead) |
| 4 | `python traditional_rag.py "Compare LoRA vs full fine-tuning and when to use each"` | Complex query — Traditional gives partial answer |
| 5 | `python agentic_rag.py "Compare LoRA vs full fine-tuning and when to use each"` | **Same query — Agent decomposes, evaluates, rewrites, gives comprehensive answer** |
| 6 | Discuss trade-offs | Latency vs quality, simple vs complex queries |

---

## ⚠️ 13. Key Talking Points for Evaluation

1. **"Traditional RAG is a pipeline, Agentic RAG is a decision-maker"**
2. **"The agent doesn't blindly use all retrieved chunks — it evaluates quality"**
3. **"Query rewriting handles the 'garbage in, garbage out' problem of embedding similarity"**
4. **"More steps = more latency, but dramatically better answers for complex queries"**
5. **"In production, you'd route simple queries to Traditional (fast) and complex to Agentic (thorough)"**

---

## 💰 14. Cost & Dependencies

| Aspect | Detail |
|--------|--------|
| **LLM Cost** | $0 — GitHub Copilot Models API (included with subscription) |
| **Vector DB** | $0 — ChromaDB (local, file-based) |
| **Infrastructure** | $0 — Runs entirely on local machine |
| **Dependencies** | 3 pip packages: `openai`, `chromadb`, `rich` |
| **Setup Time** | ~5 minutes |

---

## 🗺️ 15. Future Enhancements (If Time Permits)

| Enhancement | Complexity | Value |
|-------------|-----------|-------|
| Add web search tool to agent | Medium | Shows tool-use capability |
| Add conversation memory | Low | Shows multi-turn context |
| Add RAGAS evaluation metrics | Medium | Quantitative quality comparison |
| Hybrid routing (simple→traditional, complex→agentic) | Low | Production pattern |
| Add a `--verbose` flag for even more detail | Low | Adjustable demo depth |

---

## 🏗️ 16. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                          USER (CLI)                                  │
│         python traditional_rag.py "query"                           │
│         python agentic_rag.py "query"                               │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
              ▼                           ▼
┌──────────────────────┐    ┌──────────────────────────────┐
│   TRADITIONAL RAG    │    │        AGENTIC RAG           │
│                      │    │                              │
│  1. Embed Query      │    │  1. Analyze Query            │
│  2. Vector Search    │    │  2. Retrieve (per sub-query) │
│  3. Stuff + Generate │    │  3. Evaluate Chunks (LLM)    │
│                      │    │  4. Rewrite if needed        │
│  [Single Pass]       │    │  5. Generate (filtered)      │
│                      │    │                              │
│                      │    │  [Iterative Loop]            │
└──────────┬───────────┘    └──────────────┬───────────────┘
           │                               │
           └───────────────┬───────────────┘
                           │
              ┌────────────┴────────────┐
              │                         │
              ▼                         ▼
┌──────────────────────┐  ┌──────────────────────────────┐
│      ChromaDB        │  │   GitHub Copilot Models API  │
│   (Vector Store)     │  │                              │
│                      │  │   - gpt-4o (chat/reasoning)  │
│   - Document chunks  │  │   - text-embedding-3-small   │
│   - Embeddings       │  │                              │
│   - Metadata         │  │   Endpoint:                  │
│                      │  │   models.inference.ai.azure  │
└──────────────────────┘  └──────────────────────────────┘
```

---

*Generated for Simplilearn Evaluation Call Preparation — June 2026*
