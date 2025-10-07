# agents/graph.py

from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any
from agents.nodes import retriever_node, summarizer_node, qa_node, visualizer_node

# 🧠 Define a shared session state schema for graph nodes
class SessionState(TypedDict, total=False):
    session: str                 # session name (e.g. "Building Agents")
    query: str                   # user query or "summary"
    summary_type: str            # "Executive Summary", "Detailed Summary", "Actionable Insights"
    docs: List[str]              # retrieved text chunks
    metas: List[Dict[str, Any]]  # metadata from vector DB
    context: str                 # concatenated document context
    summary: str                 # generated summary text
    answer: str                  # final answer (for Q&A)
    keywords: List[tuple]        # keyword + score tuples
    viz_fig_data: Dict[str, Any] # visualization data for plotting

# ------------------------------------------------------------------------
# 🧩 Build the Summary Agent Graph
# ------------------------------------------------------------------------
def build_summary_graph():
    """
    Builds a multi-step LangGraph pipeline for summarization:
    1️⃣ Retrieve relevant chunks from ChromaDB
    2️⃣ Summarize using the selected summary type
    3️⃣ Extract and visualize keywords
    """
    graph = StateGraph(state_schema=SessionState)

    # Define nodes
    graph.add_node("retriever", retriever_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("visualizer", visualizer_node)

    # Entry and flow
    graph.set_entry_point("retriever")
    graph.add_edge("retriever", "summarizer")
    graph.add_edge("summarizer", "visualizer")
    graph.add_edge("visualizer", END)

    return graph.compile()

# ------------------------------------------------------------------------
# 💬 Build the Q&A Agent Graph
# ------------------------------------------------------------------------
def build_qa_graph():
    """
    Builds a LangGraph pipeline for question answering:
    1️⃣ Retrieve relevant context
    2️⃣ Generate concise answers from transcript
    3️⃣ Extract keywords for visualization
    """
    graph = StateGraph(state_schema=SessionState)

    # Define nodes
    graph.add_node("retriever", retriever_node)
    graph.add_node("qa", qa_node)
    graph.add_node("visualizer", visualizer_node)

    # Entry and flow
    graph.set_entry_point("retriever")
    graph.add_edge("retriever", "qa")
    graph.add_edge("qa", "visualizer")
    graph.add_edge("visualizer", END)

    return graph.compile()
