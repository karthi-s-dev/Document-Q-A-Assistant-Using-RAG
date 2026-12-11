"""Streamlit chat interface for the local document Q&A assistant."""
import streamlit as st

from src.config import DOCUMENTS_DIR, OLLAMA_MODEL
from src.generate import answer_question
from src.ingest import build_index

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📚")
st.title("📚 Document Q&A Assistant")
st.caption("Ask questions about the indexed documents. Answers use local retrieval and Ollama.")

with st.sidebar:
    st.subheader("Project setup")
    st.write(f"Model: `{OLLAMA_MODEL}`")
    st.write(f"Documents: `{DOCUMENTS_DIR}`")
    if st.button("Rebuild document index"):
        with st.spinner("Loading documents and creating embeddings..."):
            try:
                count = build_index(reset=True)
                st.success(f"Indexed {count} chunks.")
            except Exception as exc:
                st.error(str(exc))

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved source passages"):
                for source in message["sources"]:
                    meta = source["metadata"]
                    st.markdown(f"**{meta['source']} · page {meta['page']} · chunk {meta['chunk']}**")
                    st.write(source["text"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating an answer..."):
                result = answer_question(question)
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("Retrieved source passages"):
                    for source in result["sources"]:
                        meta = source["metadata"]
                        st.markdown(f"**{meta['source']} · page {meta['page']} · chunk {meta['chunk']}**")
                        st.write(source["text"])
            st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                              "sources": result["sources"]})
        except Exception as exc:
            st.error(str(exc))
