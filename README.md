# 🧑‍🔬 AI Data Scientist Assistant

> Upload a dataset. Ask questions in plain English. Get insights, charts, and ML recommendations — powered by **LangChain + Ollama + FAISS + Streamlit**.

---

## 📋 Table of Contents
1. [Project Overview](#overview)
2. [Architecture](#architecture)
3. [Folder Structure](#folder-structure)
4. [Installation](#installation)
5. [Running the Project](#running)
6. [How It Works](#how-it-works)
7. [Example Queries](#example-queries)
8. [n8n Integration](#n8n)
9. [Extending the Project](#extending)
10. [Troubleshooting](#troubleshooting)

---

## 🎯 Project Overview <a name="overview"></a>

This project is an AI-powered data science assistant that:

- **Accepts CSV datasets** via a clean Streamlit dashboard
- **Understands natural language questions** like "What factors influence sales?"
- **Runs automated EDA** (exploratory data analysis) with charts
- **Computes feature importance** using Random Forest
- **Detects anomalies** with Isolation Forest
- **Recommends ML models** based on dataset characteristics
- **Maintains conversation context** using FAISS vector memory
- **Integrates with n8n** workflow automation via REST API

---

## 🏗️ Architecture <a name="architecture"></a>

```
User (Browser)
     │
     ▼
Streamlit UI (app.py)
     │  ← file upload, chat interface, charts
     ▼
LangChain Agent (agent/langchain_agent.py)
     │  ← routes questions to tools, builds prompts
     ├──────────────────────────────────────────┐
     ▼                                          ▼
Ollama Local LLM                     Tool Execution
(llama3 / mistral)                   (agent/tools.py)
     │                                          │
     ▼                                          ▼
Natural Language                    Data Processing Engine
Explanation                         (Pandas + Scikit-learn)
                                               │
                                               ▼
                                    FAISS / Vector Memory
                                    (Context for follow-up Qs)

n8n Workflow (optional)
     │
     ▼
FastAPI Server (api_server.py)
     │
     ▼
LangChain Agent (same as above)
```

---

## 📁 Folder Structure <a name="folder-structure"></a>

```
project/
├── app.py                          # Main Streamlit UI
├── api_server.py                   # FastAPI server for n8n integration
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── agent/
│   ├── __init__.py
│   ├── langchain_agent.py          # LangChain agent + Ollama connection
│   └── tools.py                    # 6 analysis tools for the agent
│
├── data_processing/
│   ├── __init__.py
│   ├── eda.py                      # EDA functions + chart generators
│   └── ml_models.py                # Feature importance + ML recommendations
│
├── vector_store/
│   ├── __init__.py
│   └── faiss_store.py              # FAISS/TF-IDF vector memory
│
├── workflows/
│   └── n8n_workflow.json           # n8n workflow definition
│
└── assets/
    └── sample_sales_data.csv       # Example dataset to test with
```

---

## ⚙️ Installation <a name="installation"></a>

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai) (for local LLM)
- [n8n](https://n8n.io) (optional, for workflow automation)

### Step 1: Clone and Setup Python Environment

```bash
git clone <repo-url>
cd ai-data-scientist

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Install and Start Ollama

```bash
# Install Ollama from https://ollama.ai
# Then pull a model:
ollama pull llama3          # Recommended (4.7 GB)
# OR
ollama pull mistral         # Alternative (4.1 GB)

# Start Ollama server
ollama serve
```

### Step 3: (Optional) Setup n8n

```bash
# Install n8n globally
npm install -g n8n

# Start n8n
n8n start

# Open http://localhost:5678
# Import workflows/n8n_workflow.json via n8n UI
```

---

## 🚀 Running the Project <a name="running"></a>

### Option A: Streamlit Only (Simplest)
```bash
streamlit run app.py
# Opens at http://localhost:8501
```

### Option B: With n8n API Integration
```bash
# Terminal 1: Start the FastAPI backend
uvicorn api_server:app --host 0.0.0.0 --port 8001 --reload

# Terminal 2: Start the Streamlit UI
streamlit run app.py

# Terminal 3: Start n8n (optional)
n8n start
```

### Option C: Docker (coming soon)
```bash
docker-compose up
```

---

## 🧠 How It Works <a name="how-it-works"></a>

### 1. Dataset Upload
When you upload a CSV, the system:
- Parses it with Pandas
- Generates all EDA charts (correlation heatmap, distributions, boxplots, etc.)
- Computes a dataset summary (shape, missing values, dtypes, stats)
- Stores metadata in the FAISS vector memory

### 2. Chat Interface
When you type a question:

1. **QuestionRouter** analyzes keywords to decide which tool to call
2. **Tool executes** the appropriate analysis (e.g., correlation_analysis_tool)
3. **Ollama LLM** receives tool output + memory context + your question
4. **LLM generates** a natural language explanation
5. **Relevant charts** are displayed alongside the response
6. **Memory is updated** for context in follow-up questions

### 3. Vector Memory (FAISS)
- Dataset metadata is stored as text vectors
- Previous analysis results are stored
- Conversation history is stored
- When you ask a follow-up, relevant context is retrieved and injected into the LLM prompt

### 4. Tools Available

| Tool | Trigger Keywords | Description |
|------|-----------------|-------------|
| `dataset_summary_tool` | "summary", "overview", "describe" | Full dataset statistics |
| `correlation_analysis_tool` | "correlat", "relat", "heatmap" | Pearson correlation matrix |
| `outlier_detection_tool` | "outlier", "anomal", "unusual" | IQR + Isolation Forest |
| `feature_importance_tool` | "factor", "influence", "feature" | Random Forest importance |
| `ml_recommendation_tool` | "predict", "model", "ML" | Model suggestions + quick eval |
| `quick_stats_tool` | "column", "variable" | Per-column statistics |

---

## 💬 Example Queries <a name="example-queries"></a>

```
"Give me a complete summary of this dataset"
→ Uses: dataset_summary_tool
→ Shows: distributions, missing values charts

"What factors influence revenue?"
→ Uses: feature_importance_tool
→ Shows: feature importance bar chart

"Show correlations in this dataset"
→ Uses: correlation_analysis_tool
→ Shows: correlation heatmap

"Detect anomalies and outliers"
→ Uses: outlier_detection_tool
→ Shows: boxplots

"Which machine learning model should I use to predict sales?"
→ Uses: ml_recommendation_tool
→ Shows: model comparison + quick eval metrics

"Tell me about the price column"
→ Uses: quick_stats_tool
→ Shows: detailed column statistics
```

---

## 🔄 n8n Integration <a name="n8n"></a>

The n8n workflow (`workflows/n8n_workflow.json`) creates an HTTP automation pipeline:

```
HTTP POST /webhook/data-scientist-query
  ↓
Validate & Parse Request
  ↓
POST http://localhost:8001/analyze
  ↓
LangChain Agent runs analysis
  ↓
Log & Audit trail
  ↓
Return JSON response
```

### Testing the n8n webhook:
```bash
curl -X POST http://localhost:5678/webhook/data-scientist-query \
  -H "Content-Type: application/json" \
  -d '{"question": "Show correlations", "session_id": "test123"}'
```

### Testing the FastAPI directly:
```bash
# Upload dataset
curl -X POST http://localhost:8001/upload \
  -F "file=@assets/sample_sales_data.csv" \
  -F "session_id=test123"

# Ask a question
curl -X POST http://localhost:8001/analyze \
  -H "Content-Type: application/json" \
  -d '{"question": "What factors influence revenue?", "session_id": "test123"}'
```

---

## 🛠️ Extending the Project <a name="extending"></a>

### Adding a new Analysis Tool

1. Open `agent/tools.py`
2. Create a new `@tool` decorated function:

```python
@tool
def my_new_tool(query: str) -> str:
    """
    Description of when to use this tool.
    Input: description of input
    """
    df = get_df()
    # Your analysis logic here
    return "Result: ..."
```

3. Add it to `ALL_TOOLS` list at the bottom of `tools.py`
4. Add it to `tool_map` in `langchain_agent.py`
5. Add routing keywords in `QuestionRouter.ROUTES`

### Switching LLM Models

In the Streamlit sidebar, select from: `llama3`, `mistral`, `llama3.2`, `gemma2`, `qwen2`, `phi3`

Or change the default in `langchain_agent.py`:
```python
agent = DataScientistAgent(model_name="mistral")
```

### Adding a New Chart Type

In `data_processing/eda.py`:
```python
def plot_my_chart(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 6))
    # Your matplotlib code
    return fig_to_base64(fig)
```

Then add it to `generate_all_charts()` and reference the key in a tool's `chart_keys`.

---

## 🔧 Troubleshooting <a name="troubleshooting"></a>

### Ollama not connecting
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama
ollama serve

# Pull model if not downloaded
ollama pull llama3
```

**Note:** If Ollama is not available, the system falls back to a rule-based engine that still provides useful analysis results.

### Import errors
```bash
pip install -r requirements.txt --upgrade
```

### Port conflicts
- Streamlit default: 8501 → Change with `--server.port 8502`
- FastAPI default: 8001 → Change in `api_server.py`
- n8n default: 5678 → Change with `N8N_PORT=5679 n8n start`

### FAISS installation issues on M1/M2 Mac
```bash
pip install faiss-cpu --no-cache-dir
```

---

## 📚 Technologies Used

| Component | Technology | Purpose |
|-----------|-----------|---------|
| UI | Streamlit | Dashboard + chat interface |
| AI Agent | LangChain | Tool orchestration + prompting |
| Local LLM | Ollama | Natural language understanding |
| Data Analysis | Pandas + NumPy | EDA + data manipulation |
| ML | Scikit-learn | Feature importance + model eval |
| Vector Memory | FAISS + TF-IDF | Contextual conversation memory |
| Workflow | n8n | Automation + API routing |
| API | FastAPI | REST backend for n8n integration |
| Visualization | Matplotlib + Seaborn | Chart generation |

---

## 📝 Notes for MCA Students

This project is designed to be **educational and extensible**:

1. **Start with `data_processing/eda.py`** — understand how EDA functions work
2. **Then read `agent/tools.py`** — see how LangChain tools are created
3. **Study `agent/langchain_agent.py`** — understand the routing + LLM prompting
4. **Experiment with `app.py`** — modify the UI to add new features
5. **Try adding your own tool** — great ML project to showcase!

The architecture follows the **MVC pattern**:
- **Model**: `data_processing/`, `vector_store/`
- **View**: `app.py` (Streamlit)
- **Controller**: `agent/`

---

*Built with ❤️ using LangChain, Ollama, Streamlit, Pandas, Scikit-learn, and FAISS*
