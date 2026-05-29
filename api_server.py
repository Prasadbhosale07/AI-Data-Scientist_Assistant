# ============================================================
# api_server.py
# FastAPI REST Server — Bridge between n8n and LangChain Agent
# Start with: uvicorn api_server:app --host 0.0.0.0 --port 8001
# ============================================================

import os
import json
import tempfile
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd

# Initialize FastAPI app
app = FastAPI(
    title="AI Data Scientist Assistant API",
    description="REST API for LangChain + Ollama data analysis agent",
    version="1.0.0",
)

# Allow CORS for Streamlit frontend and n8n
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Global State (in production, use Redis or database)
# ============================================================
_sessions = {}  # session_id -> {df, memory, agent, charts}


def get_session(session_id: str):
    """Get or create a session."""
    if session_id not in _sessions:
        _sessions[session_id] = {
            "df": None, "memory": None, "agent": None, "charts": {}
        }
    return _sessions[session_id]


# ============================================================
# Request/Response Models
# ============================================================

class QueryRequest(BaseModel):
    question: str
    session_id: str = "default"


class QueryResponse(BaseModel):
    question: str
    text_response: str
    tool_used: Optional[str]
    route: Optional[str]
    charts: list
    timestamp: str
    session_id: str


class UploadResponse(BaseModel):
    success: bool
    message: str
    session_id: str
    shape: dict
    columns: list


# ============================================================
# Endpoints
# ============================================================

@app.get("/health")
def health_check():
    """Check if the API server is running."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...), session_id: str = "default"):
    """
    Upload a CSV dataset for analysis.
    Returns dataset info and creates a session.
    """
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        content = await file.read()
        df = pd.read_csv(pd.io.common.StringIO(content.decode('utf-8')))

        # Initialize agent for this session
        from agent.langchain_agent import DataScientistAgent
        from vector_store.faiss_store import DatasetMemory
        from data_processing.eda import get_dataset_summary, generate_all_charts

        session = get_session(session_id)
        memory = DatasetMemory()
        summary = get_dataset_summary(df)
        memory.store_dataset_info(summary, file.filename)
        charts = generate_all_charts(df)

        agent = DataScientistAgent()
        agent.load_dataset(df, memory, charts)

        session["df"] = df
        session["memory"] = memory
        session["agent"] = agent
        session["charts"] = charts

        return UploadResponse(
            success=True,
            message=f"Dataset '{file.filename}' loaded successfully.",
            session_id=session_id,
            shape={"rows": df.shape[0], "columns": df.shape[1]},
            columns=df.columns.tolist(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze", response_model=QueryResponse)
def analyze_query(request: QueryRequest):
    """
    Process a natural language question about the dataset.
    This is the main endpoint called by n8n.
    """
    session = get_session(request.session_id)

    if session["agent"] is None:
        raise HTTPException(
            status_code=400,
            detail="No dataset loaded for this session. Please upload a CSV first."
        )

    try:
        result = session["agent"].chat(request.question)
        return QueryResponse(
            question=request.question,
            text_response=result["text_response"],
            tool_used=result.get("tool_used"),
            route=result.get("route"),
            charts=result.get("charts", []),
            timestamp=datetime.now().isoformat(),
            session_id=request.session_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}/summary")
def get_session_summary(session_id: str):
    """Get memory summary for a session."""
    session = get_session(session_id)
    if session["memory"]:
        return session["memory"].summary_stats()
    return {"error": "No session found"}


@app.get("/sessions/{session_id}/insights")
def get_auto_insights(session_id: str):
    """Get auto-generated insights for the loaded dataset."""
    session = get_session(session_id)
    if session["agent"]:
        return {"insights": session["agent"].generate_auto_insights()}
    return {"insights": []}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=True)
