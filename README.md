# Observe AI

Agentic RAG System using LangChain, LangGraph, OpenRouter (DeepSeek V4 Flash), ChromaDB, and Neo4j for Evidence-Based Causal Analysis of Customer Interactions.

Check our solution presentation [here](Methodology%20Presentation.pdf).

Technical Report is available [here](observe_report.pdf).

<div align="center">
  
<h3>Demo Video</h3>

https://github.com/user-attachments/assets/80d326d8-dfc4-4166-a57a-99d90fe61871

</div>

---

## Requirements

- **Linux** (Ubuntu 20.04+ recommended)
- **Python 3.11**
- **uv** (Fast Python package and environment manager)
- **OpenRouter API Key** (for LLM inference using `deepseek/deepseek-v4-flash-0731`)
- **Neo4j Enterprise / Community** (version 2026.x or compatible)

---

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/Abhirup-Choudhury/ObserveAI-InterIIT-Tech-Meet-14.git
cd ObserveAI-InterIIT-Tech-Meet-14
```

### 2. Create a Python Virtual Environment with `uv`
```bash
uv venv .venv --python 3.11
source .venv/bin/activate
```

### 3. Install Dependencies with `uv`
```bash
uv pip install -r observe_ai/requirements.txt
```

### 4. Restore the Neo4j Graph Database
The knowledge graph containing conversational intent transitions and call metadata is provided as a database dump:
```bash
# Stop Neo4j service
sudo systemctl stop neo4j

# Load the database dump into Neo4j
sudo neo4j-admin database load neo4j --from-path=observe_ai/dump --overwrite-destination

# Ensure proper file permissions
sudo chown -R neo4j:neo4j /var/lib/neo4j/data

# Start Neo4j service
sudo systemctl start neo4j
```

### 5. Configure `.env` (OpenRouter API Key)
Create a `.env` file in the `observe_ai/` directory:
```bash
cd observe_ai
cp .env.example .env
```
Populate it with your **OpenRouter API Key** and Neo4j credentials:
```env
OPEN_ROUTER_KEY=
OPENROUTER_API_KEY=
GEMINI_API_KEY=
NEO4J_URI=
NEO4J_USER=
NEO4J_PASSWORD=
```

---

## Folder Structure

```
ObserveAI-InterIIT-Tech-Meet-14/
├── .venv/                         # Python virtual environment (managed by uv)
├── .env.example                   # Environment template
├── README.md                      # Project documentation
├── observe_report.pdf             # Technical Report
├── Methodology Presentation.pdf   # Solution presentation
├── Task_1 Queries Submission.csv  # Task 1 evaluation output
├── Task_2 Queries Submission.csv  # Task 2 evaluation output
└── observe_ai/                    # Core application package
    ├── bert_classifier/           # Intent classification model artifacts
    ├── causality/                 # SCM model (XGBoost) and causal schema
    ├── data/                      # Vector DB (Chroma), taxonomy, and transcripts
    │   ├── transcripts/           # Raw conversation transcripts
    │   ├── vector_db/             # Chroma vector index (680k+ chunks)
    │   ├── labelled_transcript_bert.json
    │   └── taxonomy.json          # Customer intent taxonomy
    ├── dump/                      # Neo4j database dump file
    ├── logs/                      # Application execution logs
    ├── src/                       # Agentic RAG core source code
    │   ├── app.py                 # FastAPI backend server
    │   ├── config.py              # Configuration & settings loader
    │   ├── main.py                # Pipeline orchestrator
    │   └── rag/                   # LangGraph agent, retriever, and stores
    ├── interactive_client.py      # Terminal chat window
    ├── test_query.py              # Batch runner for Task 1 queries
    ├── test_conversation.py       # Batch runner for Task 2 queries
    └── requirements.txt           # Python package dependencies
```

---

## Running the Terminal Chat Window

### Step 1: Start the Backend Service
In your terminal, activate the environment and start the agent server:
```bash
source .venv/bin/activate
cd observe_ai
python src/app.py
```
*Serving locally at `http://localhost:8000`.*

### Step 2: Open the Interactive Chat Window
In a second terminal window, launch the interactive client:
```bash
source .venv/bin/activate
cd observe_ai
python interactive_client.py
```

---

### Chat Window Functionality & Exploration

#### 1. Evidence-Based Causal Analysis (Task 1)
Analyze customer interactions to identify root causes, turning points, and systemic patterns across thousands of conversation transcripts. The agent uses multi-query rewriting, graph-guided dual retrieval, and Structural Causal Modeling (SCM) to infer causal relationships.

**Example queries to try:**
- `Why do customer escalations happen on calls?`
- `What specific phrases indicate the customer is becoming frustrated, and at which parts of the conversation do they appear?`
- `Identify the turn where the first misunderstanding between customer and agent occurs.`
- `Extract the agent's earliest apology and describe what event immediately led to it.`

**What happens behind the scenes:**
1. **Query Rewriting**: The agent rewrites the prompt into diverse causal, counterfactual, and entity-specific search queries.
2. **Intent Classification & Graph Routing**: Queries are classified into intents and mapped across Neo4j graph nodes.
3. **Dual Retrieval & Reranking**: Chroma vector search and Cross-Encoder reranking prioritize the most relevant transcript segments.
4. **Causal SCM Inference**: The Structural Causal Model calculates intervention deltas and statistical effects.
5. **Synthesis**: The LLM synthesizes an evidence-based causal explanation citing specific Case IDs and transcripts.

#### 2. Contextual Multi-Turn Follow-Ups (Task 2)
Deep-dive into specific cases, request counterfactual explanations, or investigate nuances without restating prior context. The agent maintains conversational state and semantic memory across turns.

**Example conversation flow:**
1. **Initial query**: `Why do customer escalations happen on calls?`
2. **Follow-up 1**: `Can you provide a specific example from one of those cases?`
3. **Follow-up 2**: `How could the agent in that case have prevented the escalation?`
4. **Follow-up 3**: `What happened to the customer's sentiment after that exchange?`

**What happens behind the scenes:**
- The memory router identifies previous turn summaries and candidate case context.
- The agent switches to conversational mode, executing hybrid retrieval (combining historical turn context with targeted transcript lookups).
- It cites exact Case IDs and specific dialogue lines from retrieved transcripts.

#### 3. Self-Correcting Reflection & Critique
The agent implements an automated critique reflection loop via LangGraph before returning any response:
- Verifies groundedness against retrieved transcripts (ensuring no fabricated names, policies, or quotes).
- Evaluates relevance and completeness against user requirements.
- If ungrounded claims are flagged, the agent triggers a reflection retry loop to rewrite and ground the answer before displaying it.

#### 4. Session Memory Management
- **Reset Memory**: Type `reset` in the chat window at any time to clear conversational memory and start a fresh investigation.
- **Exit**: Type `exit` to close the interactive client cleanly.
