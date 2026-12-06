"""STEP 3 - UI: a chat window on top of rag.py

Run:
    uv run streamlit run app.py
"""
import streamlit as st

from rag import answer_with_rag, answer_without_rag

st.set_page_config(page_title="RAG Chatbot", page_icon="📚")
st.title("📚 College RAG Chatbot")

# Sidebar controls: let students experiment live
with st.sidebar:
    st.header("Settings")
    use_rag = st.toggle("Use RAG (retrieve documents)", value=True)
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 8, 3)
    st.caption("Turn RAG off and ask the same question to see hallucination.")

# Streamlit reruns the script on every interaction, so history lives in session_state
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chunks"):
            with st.expander("Sources used"):
                for c in msg["chunks"]:
                    st.markdown(f"**{c['source']}** (similarity {c['score']})")
                    st.caption(c["text"])

if question := st.chat_input("Ask something about the documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if use_rag:
                result = answer_with_rag(question, top_k)
            else:
                result = answer_without_rag(question)
        st.markdown(result["answer"])
        if result["chunks"]:
            with st.expander("Sources used"):
                for c in result["chunks"]:
                    st.markdown(f"**{c['source']}** (similarity {c['score']})")
                    st.caption(c["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "chunks": result["chunks"]}
    )
