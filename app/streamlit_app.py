
import os
import sys
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.chatbot import EcosystemChatbot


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

st.title("🌿 Ecosystem Sandbox")

st.caption(
    "Scientific AI assistant for ecosystem education."
)


with st.sidebar:

    st.header("Configuration")

    st.write(
        "Fine-tuned model"
        if adapter_path
        else "Qwen3 Base Model"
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
                f"[Source {i}] {source['title']}"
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
                max_new_tokens=max_tokens
            )

        st.markdown(result["answer"])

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
