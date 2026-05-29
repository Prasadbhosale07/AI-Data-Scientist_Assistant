# ============================================================
# agent/langchain_agent.py
# LangChain AI Agent with Ollama Integration
# This is the "brain" of the Data Scientist Assistant
# ============================================================

import re
import json
from typing import Optional, Dict, Any, List
from datetime import datetime


# ============================================================
# Ollama LLM Connection
# ============================================================

def get_ollama_llm(model_name: str = "llama3", temperature: float = 0.1):
    """
    Initialize an Ollama LLM instance via LangChain's ChatOllama.
    Falls back to a mock LLM if Ollama is not running.
    
    model_name options: llama3, mistral, llama3.2, gemma2, qwen2
    """
    try:
        from langchain_community.chat_models import ChatOllama
        llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            timeout=120,  # 2 minute timeout for larger models
        )
        # Quick connectivity test
        llm.invoke("Hi")
        print(f"✅ Connected to Ollama model: {model_name}")
        return llm
    except Exception as e:
        print(f"⚠️ Ollama not available ({e}). Using fallback rule-based engine.")
        return None


# ============================================================
# Fallback Engine (when Ollama is not running)
# ============================================================

class FallbackEngine:
    """
    Rule-based response engine when Ollama/LLM is not available.
    Provides useful responses based on keyword matching.
    Uses the tool results to generate structured explanations.
    """
    
    def __init__(self):
        self.templates = {
            "summary": "Based on the dataset analysis:\n{tool_result}\n\nThis gives us a good overview of the data structure and quality. Any columns with high missing values should be handled before modeling.",
            "correlation": "The correlation analysis reveals:\n{tool_result}\n\nStrong correlations (>0.7) suggest multicollinearity, which may affect regression models. Consider these relationships when engineering features.",
            "outlier": "Anomaly detection results:\n{tool_result}\n\nOutliers can significantly impact model performance. Consider whether to remove, cap, or transform these values depending on your use case.",
            "feature": "Feature importance analysis:\n{tool_result}\n\nThe top features are the strongest predictors. Focus feature engineering efforts on these variables for maximum model impact.",
            "model": "ML model recommendations:\n{tool_result}\n\nStart with a Random Forest for quick baseline results, then explore others based on interpretability vs performance trade-offs.",
            "default": "Analysis complete:\n{tool_result}\n\nPlease ask follow-up questions about any specific aspect of the analysis.",
        }

    def generate(self, question: str, tool_result: str, tool_used: str = "default") -> str:
        key = "default"
        q_lower = question.lower()
        if any(w in q_lower for w in ["summary", "overview", "describe", "what is"]):
            key = "summary"
        elif any(w in q_lower for w in ["correlat", "relat", "depend"]):
            key = "correlation"
        elif any(w in q_lower for w in ["outlier", "anomal", "unusual", "weird"]):
            key = "outlier"
        elif any(w in q_lower for w in ["feature", "import", "factor", "influence", "affect"]):
            key = "feature"
        elif any(w in q_lower for w in ["model", "predict", "ml", "machine learn", "recommend"]):
            key = "model"
        
        return self.templates[key].format(tool_result=tool_result)


# ============================================================
# Question Router
# Decides which tool(s) to call based on the question
# ============================================================

class QuestionRouter:
    """
    Routes user questions to the appropriate analysis tool(s).
    Uses keyword matching as a lightweight alternative to full LLM-based routing.
    """

    ROUTES = {
        "summary": {
            "keywords": ["summary", "overview", "describe", "what is", "tell me about", "general info", "dataset"],
            "tool": "dataset_summary_tool",
            "chart_keys": ["distributions", "missing_values", "categorical_counts"],
        },
        "correlation": {
            "keywords": ["correlat", "relat", "connect", "link", "associat", "heatmap"],
            "tool": "correlation_analysis_tool",
            "chart_keys": ["correlation_heatmap"],
        },
        "outlier": {
            "keywords": ["outlier", "anomal", "unusual", "weird", "strange", "fraud", "detect"],
            "tool": "outlier_detection_tool",
            "chart_keys": ["boxplots"],
        },
        "feature_importance": {
            "keywords": ["factor", "influence", "affect", "impact", "important", "feature", "which variable"],
            "tool": "feature_importance_tool",
            "chart_keys": ["correlation_heatmap"],
            "needs_target": True,
        },
        "ml_recommend": {
            "keywords": ["predict", "model", "machine learn", "recommend", "forecast", "classify", "regression"],
            "tool": "ml_recommendation_tool",
            "chart_keys": [],
            "needs_target": True,
        },
        "column_stats": {
            "keywords": ["column", "variable", "field", "attribute"],
            "tool": "quick_stats_tool",
            "chart_keys": ["distributions"],
        },
    }

    def route(self, question: str, columns: List[str] = None) -> dict:
        """
        Determine which tool to use and extract target column if needed.
        Returns: {tool_name, target_col, chart_keys}
        """
        q = question.lower()
        columns = columns or []
        col_lower_map = {c.lower(): c for c in columns}

        # Find matching route
        best_route = None
        best_score = 0

        for route_name, route_info in self.ROUTES.items():
            score = sum(1 for kw in route_info["keywords"] if kw in q)
            if score > best_score:
                best_score = score
                best_route = route_name

        if not best_route:
            best_route = "summary"

        route = self.ROUTES[best_route]
        tool_name = route["tool"]
        chart_keys = route.get("chart_keys", [])

        # Extract target column from question (if needed)
        target_col = None
        if route.get("needs_target"):
            for col_lower, col_actual in col_lower_map.items():
                if col_lower in q:
                    target_col = col_actual
                    break
            # Fallback: use last column if no match (often the target)
            if not target_col and columns:
                target_col = columns[-1]

        return {
            "route": best_route,
            "tool_name": tool_name,
            "target_col": target_col,
            "chart_keys": chart_keys,
        }


# ============================================================
# Main Data Scientist Agent
# ============================================================

class DataScientistAgent:
    """
    The AI Data Scientist Agent.
    
    Workflow:
    1. Receive user question
    2. Route to appropriate tool
    3. Execute data analysis
    4. Use LLM (Ollama) to explain results
    5. Store conversation in memory
    6. Return response + relevant charts
    """

    def __init__(self, model_name: str = "llama3"):
        self.model_name = model_name
        self.llm = get_ollama_llm(model_name)
        self.fallback = FallbackEngine()
        self.router = QuestionRouter()
        self._df = None
        self._memory = None
        self._all_charts = {}

        # Import tools
        from agent.tools import (
            dataset_summary_tool, correlation_analysis_tool,
            outlier_detection_tool, feature_importance_tool,
            ml_recommendation_tool, quick_stats_tool,
        )
        self.tool_map = {
            "dataset_summary_tool": dataset_summary_tool,
            "correlation_analysis_tool": correlation_analysis_tool,
            "outlier_detection_tool": outlier_detection_tool,
            "feature_importance_tool": feature_importance_tool,
            "ml_recommendation_tool": ml_recommendation_tool,
            "quick_stats_tool": quick_stats_tool,
        }

    def load_dataset(self, df, memory=None, all_charts: dict = None):
        """Load a dataset and associated memory into the agent."""
        import pandas as pd
        from agent.tools import set_active_dataset
        
        self._df = df
        self._memory = memory
        self._all_charts = all_charts or {}
        set_active_dataset(df, memory)

    def _call_tool(self, tool_name: str, target_col: str = None) -> str:
        """Execute a specific tool and return its output."""
        tool_fn = self.tool_map.get(tool_name)
        if not tool_fn:
            return f"Tool '{tool_name}' not found."

        # Tools that need a column argument
        if tool_name in ["feature_importance_tool", "ml_recommendation_tool", "quick_stats_tool"]:
            arg = target_col or "general"
            return tool_fn.invoke(arg)
        else:
            return tool_fn.invoke("")

    def _build_llm_prompt(self, question: str, tool_result: str, context: str = "") -> str:
        """
        Construct a detailed prompt for the LLM.
        Includes dataset context, tool results, and the question.
        """
        return f"""You are an expert Data Scientist AI assistant. 
A user has uploaded a dataset and asked a question. 
You have access to analysis results from Python tools.

Dataset Context (from memory):
{context}

Tool Analysis Result:
{tool_result}

User Question: {question}

Please provide a clear, insightful explanation of the analysis results.
Be specific about the numbers and patterns found.
Mention any actionable insights or next steps.
Keep your response concise but informative (3-5 paragraphs max).
"""

    def chat(self, question: str) -> Dict[str, Any]:
        """
        Main chat method. Process a user question and return:
        - text_response: the AI's explanation
        - charts: list of relevant chart keys to display
        - tool_used: which analysis tool was called
        - tool_output: raw tool output
        """
        if self._df is None:
            return {
                "text_response": "⚠️ No dataset loaded. Please upload a CSV file first.",
                "charts": [],
                "tool_used": None,
                "tool_output": "",
            }

        # 1. Route the question
        columns = self._df.columns.tolist() if self._df is not None else []
        routing = self.router.route(question, columns)

        # 2. Execute the tool
        tool_output = self._call_tool(routing["tool_name"], routing.get("target_col"))

        # 3. Get context from memory
        context = ""
        if self._memory:
            context = self._memory.get_context_for_query(question, top_k=4)
            self._memory.add_conversation("user", question)

        # 4. Generate explanation via LLM or fallback
        if self.llm:
            try:
                prompt = self._build_llm_prompt(question, tool_output, context)
                response = self.llm.invoke(prompt)
                # ChatOllama returns an AIMessage object
                text_response = response.content if hasattr(response, 'content') else str(response)
            except Exception as e:
                print(f"LLM error: {e}, using fallback")
                text_response = self.fallback.generate(question, tool_output, routing["route"])
        else:
            text_response = self.fallback.generate(question, tool_output, routing["route"])

        # 5. Store response in memory
        if self._memory:
            self._memory.add_conversation("assistant", text_response[:500])

        # 6. Select relevant charts
        chart_keys = routing.get("chart_keys", [])
        available_charts = [k for k in chart_keys if k in self._all_charts]

        return {
            "text_response": text_response,
            "charts": available_charts,
            "tool_used": routing["tool_name"],
            "tool_output": tool_output,
            "route": routing["route"],
        }

    def generate_auto_insights(self) -> List[str]:
        """
        Auto-generate initial insights when dataset is first loaded.
        Returns a list of insight strings.
        """
        if self._df is None:
            return []

        insights = []

        try:
            from data_processing.eda import get_dataset_summary, detect_outliers
            summary = get_dataset_summary(self._df)

            n_rows = summary['shape']['rows']
            n_cols = summary['shape']['columns']
            insights.append(f"📊 Dataset has **{n_rows:,} rows** and **{n_cols} columns**")

            # Missing values
            if summary['missing_values']:
                worst_col = max(summary['missing_percentage'], key=summary['missing_percentage'].get)
                worst_pct = summary['missing_percentage'][worst_col]
                insights.append(f"⚠️ Column **'{worst_col}'** has the most missing values ({worst_pct}%)")
            else:
                insights.append("✅ **No missing values** detected in the dataset")

            # Duplicates
            if summary['duplicate_rows'] > 0:
                insights.append(f"⚠️ Found **{summary['duplicate_rows']} duplicate rows** — consider deduplication")

            # Numeric stats
            if summary['numeric_stats']:
                for col, stats in list(summary['numeric_stats'].items())[:1]:
                    if isinstance(stats.get('mean'), float):
                        insights.append(f"📈 **{col}** ranges from {stats.get('min', 0):.2f} to {stats.get('max', 0):.2f}, avg: {stats.get('mean', 0):.2f}")

            # Outliers
            outliers = detect_outliers(self._df)
            if outliers:
                most_outliers = max(outliers, key=lambda k: outliers[k]['count'])
                insights.append(f"🔍 **{most_outliers}** has {outliers[most_outliers]['count']} outliers ({outliers[most_outliers]['percentage']}%)")

        except Exception as e:
            insights.append(f"Could not auto-generate insights: {str(e)}")

        return insights
