# ============================================================
# app.py
# AI Data Scientist Assistant — Streamlit Frontend
# Run with: streamlit run app.py
#
# FIX APPLIED: Infinite rerun loop bug fixed in chat section.
# - Added duplicate question guard (already_asked check)
# - Fixed pending_question handling with st.session_state.pop()
# - send_btn must be True alongside user_input to process
# - Quick action buttons have unique keys + duplicate guard
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import json
import base64
import io
import sys
import os
from datetime import datetime

# Add project root to path so imports work correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# PAGE CONFIG — Must be first Streamlit call
# ============================================================
st.set_page_config(
    page_title="AI Data Scientist Assistant",
    page_icon="🧑‍🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS — Dark/sleek dashboard style
# ============================================================
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0e1117; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }

    /* Chat messages */
    .user-msg {
        background: linear-gradient(135deg, #1f6feb, #388bfd);
        color: white; padding: 12px 16px; border-radius: 12px 12px 2px 12px;
        margin: 8px 0; max-width: 80%; float: right; clear: both;
        font-size: 0.95rem;
    }
    .ai-msg {
        background: #161b22; color: #c9d1d9;
        border: 1px solid #30363d; padding: 12px 16px;
        border-radius: 12px 12px 12px 2px; margin: 8px 0;
        max-width: 85%; float: left; clear: both; font-size: 0.95rem;
    }
    .tool-badge {
        background: #21262d; color: #58a6ff;
        border: 1px solid #30363d; padding: 2px 8px;
        border-radius: 999px; font-size: 0.75rem; margin-top: 6px;
        display: inline-block;
    }
    .insight-card {
        background: #161b22; border: 1px solid #30363d;
        border-left: 4px solid #1f6feb; padding: 12px 16px;
        border-radius: 8px; margin: 6px 0; color: #c9d1d9;
    }
    .metric-card {
        background: #161b22; border: 1px solid #30363d;
        padding: 16px; border-radius: 10px; text-align: center;
    }
    .chat-container { max-height: 500px; overflow-y: auto; padding: 10px; }
    .clearfix::after { content: ""; display: table; clear: both; }

    /* Remove default Streamlit padding */
    .block-container { padding-top: 1rem; padding-bottom: 1rem; }

    /* Header */
    h1 { color: #e6edf3 !important; }
    h2, h3 { color: #c9d1d9 !important; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0e1117; }
    ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
def init_session():
    defaults = {
        "df": None,
        "dataset_name": None,
        "agent": None,
        "memory": None,
        "all_charts": {},
        "chat_history": [],
        "auto_insights": [],
        "ollama_model": "llama3",
        "dataset_loaded": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_agent(model_name: str = "llama3"):
    """Initialize the DataScientistAgent with the chosen Ollama model."""
    try:
        from agent.langchain_agent import DataScientistAgent
        return DataScientistAgent(model_name=model_name)
    except Exception as e:
        st.error(f"Could not initialize agent: {e}")
        return None


def process_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read uploaded CSV into a DataFrame."""
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return None


def display_chart(b64_img: str, caption: str = ""):
    """Display a base64-encoded matplotlib chart."""
    img_bytes = base64.b64decode(b64_img)
    st.image(img_bytes, caption=caption, use_container_width=True)


def generate_report(df: pd.DataFrame, chat_history: list) -> bytes:
    """Generate a downloadable text analysis report."""
    lines = [
        "=" * 60,
        "AI DATA SCIENTIST ASSISTANT — ANALYSIS REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "DATASET OVERVIEW",
        "-" * 40,
        f"Rows: {df.shape[0]:,}",
        f"Columns: {df.shape[1]}",
        f"Column Names: {', '.join(df.columns.tolist())}",
        f"Missing Values: {df.isnull().sum().sum()}",
        f"Duplicate Rows: {df.duplicated().sum()}",
        "",
        "NUMERIC STATISTICS",
        "-" * 40,
        df.describe().to_string(),
        "",
        "CONVERSATION HISTORY",
        "-" * 40,
    ]

    for turn in chat_history:
        role = "User" if turn["role"] == "user" else "AI Assistant"
        lines.append(f"\n[{role}]: {turn['content'][:500]}")
        if turn.get("tool_used"):
            lines.append(f"  [Tool: {turn['tool_used']}]")

    return "\n".join(lines).encode('utf-8')


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 🧑‍🔬 AI Data Scientist")
    st.markdown("*Powered by LangChain + Ollama + FAISS*")
    st.divider()

    # --- Dataset Upload ---
    st.markdown("### 📁 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload your dataset to begin analysis",
        label_visibility="collapsed"
    )

    if uploaded_file and (
        st.session_state.dataset_name != uploaded_file.name
    ):
        with st.spinner("🔄 Loading dataset..."):
            df = process_uploaded_file(uploaded_file)
            if df is not None:
                # Store dataset
                st.session_state.df = df
                st.session_state.dataset_name = uploaded_file.name
                st.session_state.chat_history = []

                # Initialize memory
                from vector_store.faiss_store import DatasetMemory
                from data_processing.eda import get_dataset_summary, generate_all_charts

                memory = DatasetMemory()
                summary = get_dataset_summary(df)
                memory.store_dataset_info(summary, uploaded_file.name)

                # Generate all charts
                with st.spinner("📊 Generating visualizations..."):
                    charts = generate_all_charts(df)

                # Initialize agent
                agent = load_agent(st.session_state.ollama_model)
                if agent:
                    agent.load_dataset(df, memory, charts)
                    auto_insights = agent.generate_auto_insights()
                else:
                    auto_insights = []

                # Persist to session
                st.session_state.memory = memory
                st.session_state.all_charts = charts
                st.session_state.agent = agent
                st.session_state.auto_insights = auto_insights
                st.session_state.dataset_loaded = True

                st.success(f"✅ Loaded: {uploaded_file.name}")
                st.rerun()

    # --- Dataset Info ---
    if st.session_state.dataset_loaded and st.session_state.df is not None:
        df = st.session_state.df
        st.markdown("### 📊 Dataset Info")
        col1, col2 = st.columns(2)
        col1.metric("Rows", f"{df.shape[0]:,}")
        col2.metric("Cols", df.shape[1])
        col1.metric("Numeric", len(df.select_dtypes(include=np.number).columns))
        col2.metric("Missing", df.isnull().sum().sum())

        st.divider()

    # --- Ollama Model Selector ---
    st.markdown("### 🤖 LLM Model")
    model_options = ["llama3", "mistral", "llama3.2", "gemma2", "qwen2", "phi3"]
    st.session_state.ollama_model = st.selectbox(
        "Ollama Model",
        model_options,
        help="Select local Ollama model. Make sure it's pulled: `ollama pull llama3`",
        label_visibility="collapsed"
    )

    st.divider()

    # --- Quick Action Buttons ---
    if st.session_state.dataset_loaded:
        st.markdown("### ⚡ Quick Actions")

        quick_questions = {
            "📋 Dataset Overview": "Give me a complete summary of this dataset",
            "🔗 Show Correlations": "Show correlations between all variables",
            "🎯 Feature Importance": "What are the most important features in this dataset?",
            "🔍 Detect Anomalies": "Detect anomalies and outliers in the data",
            "🤖 Recommend ML Models": "What machine learning models should I use for this data?",
        }

        for label, question in quick_questions.items():
            # ✅ FIX: unique key per button + duplicate guard
            if st.button(label, use_container_width=True, key=f"quick_{label}"):
                last = st.session_state.chat_history
                already = (
                    last
                    and last[-1].get("content") == question
                )
                if not already:
                    st.session_state["pending_question"] = question
                    st.rerun()

    st.divider()

    # --- Download Report ---
    if st.session_state.dataset_loaded and st.session_state.chat_history:
        report_bytes = generate_report(
            st.session_state.df,
            st.session_state.chat_history
        )
        st.download_button(
            label="📥 Download Report",
            data=report_bytes,
            file_name=f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    # --- Memory Stats ---
    if st.session_state.memory:
        stats = st.session_state.memory.summary_stats()
        st.caption(f"🧠 Memory: {stats['total_documents']} docs | {stats['conversation_turns']} turns")


# ============================================================
# MAIN CONTENT AREA
# ============================================================

if not st.session_state.dataset_loaded:
    # ---- WELCOME SCREEN ----
    st.markdown("""
    <div style='text-align: center; padding: 60px 20px;'>
        <h1 style='font-size: 3rem;'>🧑‍🔬 AI Data Scientist Assistant</h1>
        <p style='color: #8b949e; font-size: 1.2rem; max-width: 600px; margin: 0 auto;'>
            Upload a CSV dataset and chat with your data using natural language.
            Powered by LangChain, Ollama, FAISS, and Scikit-learn.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class='metric-card'>
            <h3>📊 Auto EDA</h3>
            <p style='color: #8b949e;'>Instant exploratory data analysis with charts, stats, and quality reports</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='metric-card'>
            <h3>🤖 AI Chat</h3>
            <p style='color: #8b949e;'>Ask questions in plain English. Get insights, predictions, and explanations</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class='metric-card'>
            <h3>🔬 ML Engine</h3>
            <p style='color: #8b949e;'>Feature importance, model recommendations, and anomaly detection</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    ### 🚀 Getting Started
    1. **Upload** a CSV file using the sidebar
    2. **Wait** for automatic analysis (charts + insights are generated)
    3. **Ask questions** like:
       - *"What factors influence sales?"*
       - *"Show correlations in this dataset"*
       - *"Detect anomalies in my data"*
       - *"Which ML model should I use to predict churn?"*

    ### 📋 Architecture
    ```
    Streamlit UI → n8n Workflow → LangChain Agent → Ollama LLM
                                       ↓                   ↓
                              Pandas + Scikit-learn   FAISS Memory
    ```

    > 💡 **Tip:** Make sure Ollama is running locally: `ollama serve` and `ollama pull llama3`
    """)

else:
    # ============================================================
    # MAIN DASHBOARD — Dataset Loaded
    # ============================================================
    df = st.session_state.df

    # Header
    st.markdown(f"## 📂 {st.session_state.dataset_name}")

    # ---- TABS ----
    tab1, tab2, tab3, tab4 = st.tabs(["💬 AI Chat", "📊 Visualizations", "🔢 Data Preview", "📋 Auto Report"])

    # ===========================================================
    # TAB 1: AI CHAT
    # ===========================================================
    with tab1:
        # Auto Insights Bar
        if st.session_state.auto_insights:
            st.markdown("### 💡 Auto-Generated Insights")
            for insight in st.session_state.auto_insights:
                st.markdown(f"""<div class='insight-card'>{insight}</div>""", unsafe_allow_html=True)
            st.markdown("---")

        # Chat History Display
        st.markdown("### 💬 Chat with Your Data")

        chat_container = st.container()
        with chat_container:
            if not st.session_state.chat_history:
                st.markdown("""
                <div style='text-align: center; color: #8b949e; padding: 30px;'>
                    <p>👆 Ask a question about your dataset below</p>
                    <p style='font-size: 0.85rem;'>Try: "What are the main patterns in this data?" or "Which features are most important?"</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                for turn in st.session_state.chat_history:
                    if turn["role"] == "user":
                        st.markdown(f"""
                        <div class='clearfix'>
                            <div class='user-msg'>👤 {turn['content']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        tool_badge = (
                            f"<div class='tool-badge'>🔧 {turn.get('tool_used', 'analysis')}</div>"
                            if turn.get('tool_used') else ""
                        )
                        st.markdown(f"""
                        <div class='clearfix'>
                            <div class='ai-msg'>
                                🤖 {turn['content']}
                                {tool_badge}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        # Show relevant charts if any
                        if turn.get("charts"):
                            for chart_key in turn["charts"]:
                                if chart_key in st.session_state.all_charts:
                                    chart_b64 = st.session_state.all_charts[chart_key]
                                    display_chart(chart_b64, caption=chart_key.replace("_", " ").title())

                        # Show tool output in expander
                        if turn.get("tool_output"):
                            with st.expander("📄 Raw Analysis Output", expanded=False):
                                st.code(turn["tool_output"], language="text")

        # ──────────────────────────────────────────────────────
        # CHAT INPUT — FIXED (no infinite rerun loop)
        # ──────────────────────────────────────────────────────
        st.markdown("---")
        col1, col2 = st.columns([6, 1])

        with col1:
            user_input = st.text_input(
                "Ask a question about your dataset...",
                key="chat_input",
                placeholder="e.g., 'What factors influence sales?' or 'Detect anomalies'",
                label_visibility="collapsed",
            )
        with col2:
            send_btn = st.button("Send 🚀", use_container_width=True)

        # ✅ FIX 1: Use .pop() so pending_question is consumed once and never re-used
        pending = st.session_state.pop("pending_question", None)

        # ✅ FIX 2: Determine question to process — only one source at a time
        question_to_process = None

        if pending:
            # Came from a Quick Action button
            question_to_process = pending
        elif send_btn and user_input and user_input.strip():
            # ✅ FIX 3: Require send_btn=True — not just user_input existing
            # This prevents re-processing on every Streamlit rerun
            question_to_process = user_input.strip()

        # ✅ FIX 4: Duplicate guard — don't process the same question twice
        if question_to_process:
            history = st.session_state.chat_history
            already_asked = (
                history
                and history[-1]["role"] == "user"
                and history[-1]["content"] == question_to_process
            )

            if not already_asked:
                if st.session_state.agent is None:
                    st.error("Agent not initialized. Please re-upload the dataset.")
                else:
                    # Add user message to history
                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": question_to_process,
                    })

                    # Run the agent
                    with st.spinner("🔍 Analyzing..."):
                        try:
                            result = st.session_state.agent.chat(question_to_process)
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": result["text_response"],
                                "tool_used": result.get("tool_used"),
                                "tool_output": result.get("tool_output"),
                                "charts": result.get("charts", []),
                            })
                        except Exception as e:
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": f"⚠️ Error during analysis: {str(e)}. Please try again.",
                                "tool_used": None,
                                "tool_output": "",
                                "charts": [],
                            })

                    # ✅ FIX 5: rerun only ONCE after adding the response
                    st.rerun()

        # Clear chat button
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat", key="clear_chat"):
                st.session_state.chat_history = []
                if st.session_state.memory:
                    st.session_state.memory.conversation_history = []
                st.rerun()

    # ===========================================================
    # TAB 2: VISUALIZATIONS
    # ===========================================================
    with tab2:
        charts = st.session_state.all_charts
        if not charts:
            st.info("No charts generated yet. Charts appear after dataset upload.")
        else:
            chart_labels = {
                "distributions": "📈 Feature Distributions",
                "correlation_heatmap": "🔥 Correlation Heatmap",
                "missing_values": "⚠️ Missing Values",
                "boxplots": "📦 Boxplots (Outliers)",
                "categorical_counts": "🏷️ Categorical Distributions",
            }

            # Display charts in a 2-column grid
            chart_keys = list(charts.keys())
            for i in range(0, len(chart_keys), 2):
                col1, col2 = st.columns(2)

                key1 = chart_keys[i]
                with col1:
                    label = chart_labels.get(key1, key1.replace("_", " ").title())
                    st.markdown(f"**{label}**")
                    display_chart(charts[key1])

                if i + 1 < len(chart_keys):
                    key2 = chart_keys[i + 1]
                    with col2:
                        label = chart_labels.get(key2, key2.replace("_", " ").title())
                        st.markdown(f"**{label}**")
                        display_chart(charts[key2])

    # ===========================================================
    # TAB 3: DATA PREVIEW
    # ===========================================================
    with tab3:
        st.markdown("### 🔢 Dataset Preview")

        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            n_rows = st.slider("Rows to display", 5, min(200, len(df)), 20)
        with col2:
            selected_cols = st.multiselect(
                "Filter columns",
                df.columns.tolist(),
                default=df.columns.tolist()[:min(10, len(df.columns))],
            )
        with col3:
            show_dtypes = st.checkbox("Show data types", value=False)

        # Display dataframe
        display_df = df[selected_cols].head(n_rows) if selected_cols else df.head(n_rows)
        st.dataframe(display_df, use_container_width=True, height=400)

        # Column info
        if show_dtypes:
            st.markdown("### 📋 Column Information")
            dtype_df = pd.DataFrame({
                "Column": df.columns,
                "Type": df.dtypes.astype(str),
                "Non-Null": df.count(),
                "Null": df.isnull().sum(),
                "Null%": (df.isnull().mean() * 100).round(2),
                "Unique": df.nunique(),
            }).reset_index(drop=True)
            st.dataframe(dtype_df, use_container_width=True)

        # Download CSV
        csv_bytes = df.to_csv(index=False).encode()
        st.download_button(
            "📥 Download as CSV",
            data=csv_bytes,
            file_name=f"processed_{st.session_state.dataset_name}",
            mime="text/csv",
        )

    # ===========================================================
    # TAB 4: AUTO REPORT
    # ===========================================================
    with tab4:
        st.markdown("### 📋 Automated Dataset Report")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 📊 Basic Statistics")
            st.dataframe(df.describe().round(3), use_container_width=True)

        with col2:
            st.markdown("#### 🔍 Data Quality")
            missing = df.isnull().sum()
            missing_pct = (missing / len(df) * 100).round(2)
            quality_df = pd.DataFrame({
                "Column": df.columns,
                "Dtype": df.dtypes.astype(str),
                "Missing Count": missing,
                "Missing %": missing_pct,
                "Unique Values": df.nunique(),
            }).reset_index(drop=True)
            st.dataframe(quality_df, use_container_width=True)

        st.divider()

        # Correlation matrix
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(numeric_cols) >= 2:
            st.markdown("#### 🔗 Correlation Matrix")
            corr = df[numeric_cols].corr().round(3)
            st.dataframe(
                corr.style.background_gradient(cmap='RdYlGn', axis=None),
                use_container_width=True
            )

        st.divider()

        # ML column selector
        st.markdown("#### 🎯 Feature Importance Analysis")
        target_options = df.columns.tolist()
        target_col = st.selectbox(
            "Select target column:",
            target_options,
            index=len(target_options) - 1
        )

        if st.button("🚀 Run Feature Importance", use_container_width=True, key="run_fi"):
            with st.spinner("Training Random Forest..."):
                from data_processing.ml_models import get_feature_importance, run_quick_model

                fi_result = get_feature_importance(df, target_col)

                if "error" in fi_result:
                    st.error(fi_result["error"])
                else:
                    st.success(f"Task type detected: **{fi_result['task_type'].upper()}**")

                    # Display feature importance chart
                    if fi_result.get("chart"):
                        display_chart(fi_result["chart"], caption="Feature Importance")

                    # Display table
                    fi_df = pd.DataFrame(fi_result["feature_importances"])
                    st.dataframe(fi_df.head(15), use_container_width=True)

                    # Run quick model
                    metrics = run_quick_model(df, target_col)
                    if "error" not in metrics:
                        st.markdown("#### ⚡ Quick Model Evaluation")
                        metric_cols = st.columns(4)
                        if metrics.get("accuracy"):
                            metric_cols[0].metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
                            metric_cols[1].metric("CV Accuracy", f"{metrics['cv_mean_accuracy']*100:.1f}%")
                        if metrics.get("r2_score") is not None:
                            metric_cols[0].metric("R² Score", f"{metrics['r2_score']:.4f}")
                            metric_cols[1].metric("MAE", f"{metrics['mae']:.4f}")
                            metric_cols[2].metric("RMSE", f"{metrics['rmse']:.4f}")
                            metric_cols[3].metric("CV R²", f"{metrics['cv_mean_r2']:.4f}")