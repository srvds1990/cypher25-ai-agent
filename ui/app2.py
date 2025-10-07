# ui/app.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from db.vector_store import list_sessions
from agents.graph import build_summary_graph, build_qa_graph
import plotly.express as px

# --- Page Configuration ---
st.set_page_config(
    page_title="Cypher25 AI Companion",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS Styling ---
st.markdown("""
    <style>
    /* General Background and Typography */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
        font-family: 'Segoe UI', sans-serif;
    }

    /* Title Styling */
    .main-title {
        font-size: 42px;
        font-weight: 900;
        color: #00ADB5;
        text-align: center;
        margin-bottom: -10px;
    }
    .subtitle {
        text-align: center;
        color: #B0B0B0;
        font-size: 17px;
        margin-bottom: 25px;
    }

    /* Cards */
    .card {
        background-color: #1A1D23;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.35);
        margin-bottom: 20px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .card:hover {
        transform: scale(1.01);
        box-shadow: 0 6px 14px rgba(0,0,0,0.45);
    }

    /* Buttons */
    div.stButton > button {
        background-color: #00ADB5 !important;
        color: white !important;
        border: none;
        border-radius: 8px;
        padding: 0.6em 1.2em;
        font-weight: 600;
    }
    div.stButton > button:hover {
        background-color: #06C1CF !important;
        transform: scale(1.03);
        transition: 0.15s ease-in-out;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #111418;
        color: #FAFAFA;
    }
    .session-card {
        background-color: #1E2229;
        padding: 12px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 10px;
        cursor: pointer;
        transition: 0.2s ease;
    }
    .session-card:hover {
        background-color: #00ADB520;
    }
    .session-img {
        border-radius: 8px;
        width: 100%;
        height: 130px;
        object-fit: cover;
    }

    /* Headers and Sections */
    h2, h3, h4 {
        color: #00ADB5 !important;
    }

    /* Plot background */
    .plotly {
        background-color: #1A1D23 !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
    <h1 class="main-title">🤖 Cypher25 — AI Knowledge Companion</h1>
    <p class="subtitle">Transforming conference transcripts into executive intelligence</p>
""", unsafe_allow_html=True)

# --- Sidebar: Session Gallery ---
st.sidebar.title("📚 Select a Session")
sessions = list_sessions()

session_images = {
    "Building Agents": "https://images.unsplash.com/photo-1605902711622-cfb43c4437d1?q=80&w=800",
    "GenAI Transforming Document Intelligence": "https://images.unsplash.com/photo-1603791452906-bb9af7e7d1c5?q=80&w=800",
    "Next Gen Agentic AI Use Cases": "https://images.unsplash.com/photo-1677442136019-21780ecad995?q=80&w=800",
    "Systematic AI": "https://images.unsplash.com/photo-1677442136019-21780ecad995?q=80&w=800",
    "Uber Latest AI": "https://images.unsplash.com/photo-1581093588401-22ad16f0b9a3?q=80&w=800"
}

if "selected_session" not in st.session_state:
    st.session_state.selected_session = None

for sess in sessions:
    with st.sidebar:
        if sess in session_images:
            st.image(session_images[sess], use_container_width=True)
        if st.button(f"🎯 {sess}", use_container_width=True):
            st.session_state.selected_session = sess

st.sidebar.markdown("---")
st.sidebar.info("💡 Select a session to generate summaries or run intelligent Q&A.")

# --- Main Content Area ---
if st.session_state.selected_session:
    st.markdown(f"""
    <div style="background-color:#1A1D23; padding:15px; border-radius:10px; margin:15px 0;">
        <h2 style="color:#FAFAFA; text-align:center;">🎯 {st.session_state.selected_session}</h2>
    </div>
    """, unsafe_allow_html=True)

    # Input: User Question
    question = st.text_input("💬 Ask a question about this session:", key="query_input")

    # Build graphs
    summary_graph = build_summary_graph()
    qa_graph = build_qa_graph()

    # Layout Columns
    col1, col2 = st.columns([1, 1])

    # --- Left Column: Summary ---
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 🧠 Generate Intelligent Summary")

        summary_type = st.selectbox(
            "Choose your summary focus:",
            ["Executive Summary", "Detailed Summary", "Actionable Insights"],
            index=0,
            key="summary_type_select"
        )

        if st.button("📑 Summarize Session", use_container_width=True):
            with st.spinner("🧩 Summarizing with AI agents..."):
                result = summary_graph.invoke({
                    "session": st.session_state.selected_session,
                    "query": "summary",
                    "summary_type": summary_type
                })

            st.success("✅ Summary generated successfully!")
            st.subheader("📝 Summary Output")
            st.markdown(result.get("summary", result.get("answer", "_No summary returned_")))

            st.subheader("📊 Keyword Insights")
            viz = result.get("viz_fig_data")
            if viz and viz.get("terms"):
                df = {"term": viz["terms"], "score": viz["scores"]}
                fig = px.bar(df, x="score", y="term", orientation="h",
                             title="Top Session Keywords")
                fig.update_layout(
                    title_x=0.5,
                    xaxis_title="Relevance Score",
                    yaxis_title="Keywords",
                    plot_bgcolor="#1A1D23",
                    paper_bgcolor="#1A1D23",
                    font=dict(color="#FAFAFA")
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No keywords extracted.")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- Right Column: Q&A ---
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 🤖 Ask the AI Agent")

        if st.button("💬 Run Agent Query", use_container_width=True) and question:
            with st.spinner("Thinking... generating response 🧠"):
                result = qa_graph.invoke({
                    "session": st.session_state.selected_session,
                    "query": question
                })
            st.success("✅ Agent response ready!")
            st.subheader("🔍 AI Agent Answer")
            st.markdown(result.get("answer", "_No answer returned_"))
        elif not question:
            st.info("Enter a question above to ask the agent.")
        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.info("📌 Please select a session from the sidebar to start exploring.")
