# ============================================================
# vector_store/faiss_store.py
# FAISS Vector Memory for Dataset Context
# Stores metadata, analysis results, and user questions
# for contextual AI conversations
# ============================================================

import json
import os
import hashlib
from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np

# We use a simple TF-IDF-based embedding approach as a fallback
# when Ollama embeddings are not available
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class SimpleVectorStore:
    """
    A lightweight in-memory vector store using TF-IDF embeddings.
    Used as fallback when FAISS is not available, or as the primary store
    for smaller datasets.
    
    Stores documents as text chunks with metadata.
    Retrieves semantically similar documents via cosine similarity.
    """

    def __init__(self):
        self.documents: List[str] = []
        self.metadata: List[Dict] = []
        self.vectorizer = TfidfVectorizer(max_features=512) if SKLEARN_AVAILABLE else None
        self._fitted = False

    def add_document(self, text: str, metadata: dict = None):
        """Add a text document with optional metadata to the store."""
        self.documents.append(text)
        self.metadata.append(metadata or {})
        self._fitted = False  # Mark as needing re-fit

    def add_documents(self, texts: List[str], metadatas: List[dict] = None):
        """Add multiple documents at once."""
        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas else {}
            self.add_document(text, meta)

    def _fit_vectorizer(self):
        """Fit TF-IDF vectorizer on all documents."""
        if self.vectorizer and len(self.documents) > 0:
            self.vectors = self.vectorizer.fit_transform(self.documents)
            self._fitted = True

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Find most similar documents to a query using cosine similarity.
        Returns list of {text, metadata, score} dicts.
        """
        if not self.documents:
            return []

        if not self._fitted:
            self._fit_vectorizer()

        if not self._fitted:
            # Fallback: return recent documents
            return [
                {"text": doc, "metadata": meta, "score": 1.0}
                for doc, meta in zip(self.documents[-top_k:], self.metadata[-top_k:])
            ]

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.vectors).flatten()
        top_indices = similarities.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadata[idx],
                    "score": float(similarities[idx]),
                })
        return results

    def get_context_string(self, query: str, top_k: int = 3) -> str:
        """
        Get a formatted context string from the most relevant documents.
        Used to inject dataset context into the LLM prompt.
        """
        results = self.search(query, top_k=top_k)
        if not results:
            return "No previous context available."

        context_parts = []
        for i, r in enumerate(results, 1):
            meta_str = ""
            if r["metadata"].get("type"):
                meta_str = f"[{r['metadata']['type'].upper()}]"
            context_parts.append(f"{i}. {meta_str} {r['text'][:400]}")

        return "\n".join(context_parts)

    def clear(self):
        """Clear all stored documents."""
        self.documents = []
        self.metadata = []
        self._fitted = False

    def __len__(self):
        return len(self.documents)


class DatasetMemory:
    """
    High-level memory manager for dataset context.
    Stores:
    - Dataset metadata (columns, types, shape)
    - Analysis results (summaries, correlations, outliers)
    - User conversation history
    - ML insights
    """

    def __init__(self):
        self.store = SimpleVectorStore()
        self.session_id = hashlib.md5(str(datetime.now()).encode()).hexdigest()[:8]
        self.dataset_name = None
        self.conversation_history: List[Dict] = []

    def store_dataset_info(self, df_info: dict, dataset_name: str = "dataset"):
        """Store dataset metadata as searchable documents."""
        self.dataset_name = dataset_name

        # Store basic info
        basic_text = (
            f"Dataset '{dataset_name}' has {df_info['shape']['rows']} rows and "
            f"{df_info['shape']['columns']} columns. "
            f"Numeric columns: {', '.join(df_info['column_types']['numeric'])}. "
            f"Categorical columns: {', '.join(df_info['column_types']['categorical'])}. "
            f"Duplicate rows: {df_info['duplicate_rows']}. "
            f"Memory: {df_info['memory_usage_mb']} MB."
        )
        self.store.add_document(basic_text, {"type": "dataset_info", "dataset": dataset_name})

        # Store missing values info
        if df_info.get("missing_values"):
            missing_text = (
                f"Missing values in dataset '{dataset_name}': "
                + ", ".join([f"{col}: {pct}%" for col, pct in df_info.get("missing_percentage", {}).items()])
            )
            self.store.add_document(missing_text, {"type": "missing_values", "dataset": dataset_name})

        # Store numeric stats
        if df_info.get("numeric_stats"):
            for col, stats in df_info["numeric_stats"].items():
                stat_text = (
                    f"Column '{col}' statistics: "
                    f"mean={stats.get('mean', 'N/A'):.4f}, "
                    f"std={stats.get('std', 'N/A'):.4f}, "
                    f"min={stats.get('min', 'N/A'):.4f}, "
                    f"max={stats.get('max', 'N/A'):.4f}, "
                    f"median={stats.get('50%', 'N/A'):.4f}"
                ) if isinstance(stats.get('mean'), float) else f"Column '{col}': {json.dumps(stats)[:200]}"
                self.store.add_document(stat_text, {"type": "column_stats", "column": col})

    def store_analysis_result(self, analysis_type: str, result: dict):
        """Store analysis results (correlations, anomalies, etc.)."""
        result_text = f"Analysis result [{analysis_type}]: {json.dumps(result)[:600]}"
        self.store.add_document(result_text, {
            "type": "analysis_result",
            "analysis_type": analysis_type,
            "timestamp": datetime.now().isoformat(),
        })

    def store_correlation_info(self, corr_data: dict):
        """Store correlation pairs for retrieval."""
        if corr_data.get("top_pairs"):
            pairs_text = "Top correlations: " + ", ".join([
                f"{p['col_a']}↔{p['col_b']} ({p['correlation']:.3f})"
                for p in corr_data["top_pairs"][:8]
            ])
            self.store.add_document(pairs_text, {"type": "correlations"})

    def store_ml_insights(self, target_col: str, importance_data: dict):
        """Store feature importance insights."""
        if importance_data.get("feature_importances"):
            top5 = importance_data["feature_importances"][:5]
            insight_text = (
                f"Feature importance for target '{target_col}': "
                + ", ".join([f"{f['feature']} ({f['importance']:.4f})" for f in top5])
            )
            self.store.add_document(insight_text, {"type": "feature_importance", "target": target_col})

    def add_conversation(self, role: str, content: str):
        """Add a message to conversation history."""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })
        # Also store in vector store for semantic retrieval
        self.store.add_document(
            f"{role.upper()}: {content[:300]}",
            {"type": "conversation", "role": role}
        )

    def get_context_for_query(self, query: str, top_k: int = 5) -> str:
        """Build a rich context string from stored knowledge for a given query."""
        return self.store.get_context_string(query, top_k=top_k)

    def get_conversation_history(self, last_n: int = 6) -> List[Dict]:
        """Return the last N conversation turns."""
        return self.conversation_history[-last_n:]

    def clear_session(self):
        """Reset all memory for a new dataset session."""
        self.store.clear()
        self.conversation_history = []
        self.dataset_name = None

    def summary_stats(self) -> dict:
        """Return stats about what's stored in memory."""
        return {
            "total_documents": len(self.store),
            "conversation_turns": len(self.conversation_history),
            "dataset": self.dataset_name,
            "session_id": self.session_id,
        }
