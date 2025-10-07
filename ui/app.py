# ui/app.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from db.vector_store import list_sessions
from agents.graph import build_summary_graph, build_qa_graph
import plotly.express as px

# --- Page Setup ---
st.set_page_config(
    page_title="Cypher25 AI Companion",
    page_icon="🤖",
    layout="wide"
)

# --- Session Card Config (replace images with your assets or URLs) ---
SESSION_CARDS = {
    "Building Agents": {
        "image": "https://cdn-icons-png.flaticon.com/512/4712/4712104.png",
        "desc": "How AI Agents are designed, orchestrated and operationalized."
    },
    "GenAI Transforming Document Intelligence": {
        "image": "https://cdn-icons-png.flaticon.com/512/4325/4325004.png",
        "desc": "Generative AI advances in document understanding and automation."
    },
    "Next Gen Agentic AI Use Cases": {
        "image": "https://cdn-icons-png.flaticon.com/512/5027/5027403.png",
        "desc": "Emerging practical agentic workflows and enterprise scenarios."
    },
    "Systematic AI": {
        "image": "https://cdn-icons-png.flaticon.com/512/4260/4260905.png",
        "desc": "Frameworks and architectures for building reliable AI systems."
    },
    "Uber Latest AI": {
        "image": "https://cdn-icons-png.flaticon.com/512/4086/4086788.png",
        "desc": "Insights on Uber's latest AI innovations in mobility and optimization."
    },
}

# --- Custom CSS Styling ---
st.markdown("""
    <style>
    .stApp { background-color: #0E1117; color: #FAFAFA; }

    .main-title { font-size: 38px; font-weight: 800; color: #00ADB5; text-align: center; margin-bottom: 0px; }
    .subtitle { text-align: center; color: #B0B0B0; font-size: 16px; margin-bottom: 18px; }

    .card {
        background-color: #1A1D23;
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.35);
        margin-bottom: 18px;
    }

    .sidebar .stButton button {
        background-color: #00ADB5;
        border-radius: 8px;
        color: white;
        font-weight: 600;
        width: 100%;
    }
    .sidebar .stButton button:hover {
        background-color: #06C1CF;
        transform: scale(1.02);
    }

    div.stButton > button {
        background-color: #00ADB5;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.45em 0.9em;
        font-weight: 600;
    }
    div.stButton > button:hover {
        background-color: #06C1CF;
        transform: scale(1.02);
    }

    /* Bullet list styling */
    ul { padding-left: 1.0rem; }
    li { margin-bottom: 6px; }

    /* Textarea styling */
    textarea {
        border-radius: 8px !important;
        background-color: #0E1117 !important;
        color: #FAFAFA !important;
        border: 1px solid #00ADB5 !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
    <h1 class="main-title">🤖 Cypher25 — AI Knowledge Companion</h1>
    <p class="subtitle">Summarize, analyze & explore AI conference sessions effortlessly</p>
""", unsafe_allow_html=True)

# --- Sidebar Session Cards ---
st.sidebar.title("📚 Available Sessions")

for sess_name, info in SESSION_CARDS.items():
    with st.sidebar.container():
        st.image(info["image"], use_container_width=True)
        st.markdown(f"**{sess_name}**")
        st.caption(info.get("desc", ""))
        if st.button(f"Select: {sess_name}", key=f"select_{sess_name}"):
            st.session_state.selected_session = sess_name
    st.sidebar.markdown("---")

# Add sessions from DB (if any)
stored_sessions = list_sessions()
extra_sessions = [s for s in stored_sessions if s not in SESSION_CARDS]
if extra_sessions:
    st.sidebar.markdown("### 🔎 Other Ingested Sessions")
    for s in extra_sessions:
        if st.sidebar.button(s, key=f"select_extra_{s}"):
            st.session_state.selected_session = s

st.sidebar.markdown("---")
st.sidebar.info("💡 Choose a session and then generate a summary or ask your custom question.")

# --- Main Panel ---
if st.session_state.get("selected_session"):
    header_img = SESSION_CARDS.get(st.session_state.selected_session, {}).get("image")
    if header_img:
        st.image(header_img, use_container_width=True)

    st.markdown(f"""
    <div style="background-color:#1A1D23; padding:12px; border-radius:10px; margin:12px 0;">
        <h2 style="color:#FAFAFA; text-align:center;">🎯 {st.session_state.selected_session}</h2>
    </div>
    """, unsafe_allow_html=True)

    # Build graphs
    summary_graph = build_summary_graph()
    qa_graph = build_qa_graph()

    col1, col2 = st.columns([1, 1])

    # --- LEFT: Summary Section ---
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 🧠 Choose Summary Type")
        summary_type = st.selectbox(
            "Select how you want the summary to be generated:",
            ["Executive Summary", "Detailed Summary", "Actionable Insights"],
            index=0,
            key="summary_type_select"
        )

        if st.button("📑 Summarize Session", use_container_width=True):
            with st.spinner("Generating high-level summary... please wait ⏳"):
                result = summary_graph.invoke({
                    "session": st.session_state.selected_session,
                    "query": "summary",
                    "summary_type": summary_type
                })

            st.success("✅ Summary Ready!")

            st.subheader("📝 Summary")
            summary_text = result.get("summary", result.get("answer", "_No summary returned_"))
            st.markdown(summary_text, unsafe_allow_html=True)

            st.subheader("📊 Keywords")
            viz = result.get("viz_fig_data")
            if viz and viz.get("terms"):
                df = {"term": viz["terms"], "score": viz["scores"]}
                fig = px.bar(df, x="score", y="term", orientation="h",
                             title="Top Keywords (Relevance Score)")
                fig.update_layout(
                    title_x=0.5,
                    xaxis_title="Importance",
                    yaxis_title="",
                    plot_bgcolor="#1A1D23",
                    paper_bgcolor="#1A1D23",
                    font=dict(color="#FAFAFA"),
                    margin=dict(l=0, r=0, t=30, b=0),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No keywords available.")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- RIGHT: Q&A Section ---
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 💬 Ask a Question About This Session")

        # 1️⃣ Run Agent button on top
        run_agent = st.button("💬 Run Agent on Query", use_container_width=True)

        # 2️⃣ Textarea below button
        question = st.text_area(
            "✍️ Type your question here:",
            placeholder="e.g., What are the key challenges discussed in this session?",
            key="query_input",
            height=100
        )

        if run_agent and question.strip():
            with st.spinner("Running agent..."):
                result = qa_graph.invoke({
                    "session": st.session_state.selected_session,
                    "query": question
                })
            st.success("✅ Agent Response Ready!")
            st.subheader("🤖 Agent Answer")
            st.markdown(result.get("answer", "_No answer returned_"), unsafe_allow_html=True)
        elif run_agent and not question.strip():
            st.warning("⚠️ Please type a question before running the agent.")
        else:
            st.info("Enter a question above and click 'Run Agent on Query'.")
        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown("""
        <div style="background-color:#1A1D23; padding:20px; border-radius:12px;">
            <h3 style="color:#FAFAFA; text-align:center;">Welcome to Cypher25 AI Companion</h3>
            <p style="color:#B0B0B0; text-align:center;">Select a session from the sidebar to begin. Use the summary type selector to customize the output.</p>
        </div>
    """, unsafe_allow_html=True)
