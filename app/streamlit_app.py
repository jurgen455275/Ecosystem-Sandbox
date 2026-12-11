
import os
import sys
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.chatbot import DEFAULT_RAG_MIN_SCORE, EcosystemChatbot


st.set_page_config(
    page_title="Ecosystem Sandbox",
    page_icon="🌿",
    layout="wide"
)


@st.cache_resource
def load_chatbot(model_name, adapter_path):

    return EcosystemChatbot(
        model_name=model_name,
        adapter_path=adapter_path
    )


model_name = os.getenv(
    "MODEL_NAME",
    "Qwen/Qwen3-0.6B"
)

adapter_path = (
    os.getenv("ADAPTER_PATH") or None
)

try:
    default_min_score = float(
        os.getenv("RAG_MIN_SCORE", DEFAULT_RAG_MIN_SCORE)
    )
except ValueError:
    default_min_score = DEFAULT_RAG_MIN_SCORE

st.title("🌿 Ecosystem Sandbox")

st.caption(
    "Scientific AI assistant for ecosystem education."
)


with st.sidebar:

    st.header("Configuration")

    if adapter_path:
        st.write(f"Fine-tuned model: `{adapter_path}`")
    else:
        st.warning(
            "ADAPTER_PATH is not set: running the Qwen3 base model "
            "without the fine-tuned adapter."
        )

    use_rag = st.toggle(
        "Enable scientific RAG",
        value=True
    )

    top_k = st.slider(
        "Retrieved fragments",
        min_value=1,
        max_value=5,
        value=3
    )

    min_score = st.slider(
        "Minimum similarity",
        min_value=0.70,
        max_value=0.90,
        value=min(max(default_min_score, 0.70), 0.90),
        step=0.005,
        format="%.3f",
        help=(
            "Fragments below this cosine similarity are discarded. "
            "If none pass, the model is told there is no evidence."
        )
    )

    max_tokens = st.slider(
        "Maximum response tokens",
        min_value=100,
        max_value=600,
        value=350,
        step=50
    )

    if st.button("Clear conversation"):

        st.session_state.messages = []

        st.rerun()


with st.spinner("Loading AI models..."):

    chatbot = load_chatbot(
        model_name,
        adapter_path
    )


with st.sidebar:

    st.divider()

    st.header("Knowledge Base")

    config = chatbot.rag.config

    st.metric(
        "Documents",
        config.get("documents", "N/A")
    )

    st.metric(
        "Scientific fragments",
        config.get("total_chunks", "N/A")
    )

    st.metric(
        "Embedding dimensions",
        config.get("embedding_dimension", "N/A")
    )

    st.caption(
        f"Device: {chatbot.device}"
    )


if "messages" not in st.session_state:

    st.session_state.messages = []


def display_sources(sources):

    if not sources:
        return

    with st.expander("Scientific sources"):

        for i, source in enumerate(sources, 1):

            st.write(
                f"[Source {i}] {source.get('title') or 'Untitled'}"
            )

            url = source.get("url")

            if url:
                st.write(url)

            doi = source.get("doi")

            if doi:
                st.caption(f"DOI: {doi}")

            score = source.get("score")

            if score is not None:

                st.caption(
                    f"Similarity: {score:.4f}"
                )


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        display_sources(
            message.get("sources", [])
        )


question = st.chat_input(
    "Ask about biodiversity and ecosystems..."
)


if question:

    history = [
        {
            "role": msg["role"],
            "content": msg["content"]
        }
        for msg in st.session_state.messages
    ]

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Generating response..."):

            result = chatbot.ask(
                question=question,
                use_rag=use_rag,
                top_k=top_k,
                history=history,
                max_new_tokens=max_tokens,
                min_score=min_score
            )

        st.markdown(result["answer"])

        if use_rag and not result["sources"]:
            st.caption(
                "No fragment passed the similarity cutoff; "
                "the answer has no retrieved evidence."
            )

        display_sources(result["sources"])

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieval",
            f"{result['retrieval_time']:.3f}s"
        )

        col2.metric(
            "Generation",
            f"{result['generation_time']:.2f}s"
        )

        col3.metric(
            "Total",
            f"{result['total_time']:.2f}s"
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"]
    })
