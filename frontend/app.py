import os
import re
import secrets
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

from frontend.components.api import APIError, request
from frontend.components.chat import render_turn, transcript

load_dotenv()
st.set_page_config(page_title="Knowledge Assistant", page_icon="📚", layout="wide")
state = st.session_state


def new_chat():
    chat_id = uuid4().hex
    state.chats[chat_id] = []
    state.active_chat = chat_id
    state.pop("chat_picker", None)


if "token" not in state:
    state.token = secrets.token_hex(32)
    state.chats = {}
    state.uploader = 0
    new_chat()


def api(method, path, **kwargs):
    return request(method, path, state.token, **kwargs)


try:
    health = api("GET", "/health")
    documents = api("GET", "/documents")
except APIError as error:
    st.title("Knowledge Assistant")
    st.error(str(error))
    if st.button("Retry connection"):
        st.rerun()
    st.stop()

with st.sidebar:
    st.markdown("### 📚 Knowledge Assistant")
    if st.button("New conversation", width="stretch"):
        new_chat()
        st.rerun()
    chat_ids = list(reversed(state.chats))
    state.active_chat = st.selectbox(
        "Conversations", chat_ids, index=chat_ids.index(state.active_chat),
        format_func=lambda key: state.chats[key][0]["text"][:45] if state.chats[key] else "New conversation",
        key="chat_picker",
    )

    st.divider()
    st.subheader("Documents")
    files = st.file_uploader("Add PDF, DOCX, or TXT", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True, key=f"upload_{state.uploader}")
    with st.expander("Processing settings"):
        chunk_size = st.number_input("Chunk size in tokens", min_value=16, max_value=8192,
                                     value=int(os.getenv("CHUNK_SIZE", "500")))
        overlap = st.number_input("Overlap in tokens", min_value=0, max_value=8191,
                                  value=int(os.getenv("CHUNK_OVERLAP", "100")))
        st.caption("The embedding model determines the effective maximum. Overlap must fit within it.")
    if st.button("Index documents", type="primary", width="stretch", disabled=not files):
        results = []
        progress = st.progress(0, text="Extracting text and generating embeddings")
        for count, file in enumerate(files, 1):
            try:
                results.extend(api("POST", "/upload", files=[("files", (file.name, file.getvalue(), file.type))],
                                   data={"chunk_size": chunk_size, "chunk_overlap": overlap}))
            except APIError as error:
                results.append({"status": "rejected", "name": file.name, "error": str(error)})
            progress.progress(count / len(files), text=f"Processed {count} of {len(files)} files")
        state.upload_results = results
        state.uploader += 1
        st.rerun()
    for item in state.pop("upload_results", []):
        safe_name = re.sub(r"([^\w\s])", r"\\\1", item["name"])
        status = item["status"]
        if status == "indexed":
            st.success(f"Indexed {safe_name}")
        elif status == "duplicate":
            st.info(f"Already indexed: {safe_name}")
        else:
            st.error(f"{safe_name} · {item['error']}")

    if not documents:
        st.caption("Uploaded documents will appear here.")
    for document in documents:
        with st.expander(re.sub(r"([^\w\s])", r"\\\1", document["name"])):
            st.text(f"Indexed · {document['size'] / 1024:.1f} KiB · {document['chunk_count']} chunks")
            if document["page_count"] is not None:
                st.text(f"{document['page_count']} pages")
            st.text(document["preview"])
            if st.button("Delete document", key=f"delete_{document['id']}"):
                try:
                    api("DELETE", f"/documents/{document['id']}")
                    st.rerun()
                except APIError as error:
                    st.error(str(error))

    st.divider()
    with st.expander("Retrieval settings"):
        top_k = st.slider("Passages", 1, 20, int(os.getenv("TOP_K", "5")))
        threshold = st.slider("Minimum cosine similarity", -1.0, 1.0,
                              float(os.getenv("SIMILARITY_THRESHOLD", "0.30")), 0.01)
        names = {doc["id"]: doc["name"] for doc in documents}
        selected = st.selectbox("Search in", [None, *names],
                                format_func=lambda item: names[item] if item else "All documents")

st.title("Knowledge Assistant")
st.caption(f"Document search and question answering · {health['llm_provider'].title()} mode")
chat_tab, dashboard = st.tabs(["Chat", "Knowledge base"])
turns = state.chats[state.active_chat]

with chat_tab:
    question = None
    if not turns:
        with st.container(border=True):
            if documents:
                st.markdown("#### Ask a question about your documents")
                st.caption("Try a question using the text you uploaded.")
                columns = st.columns(2)
                suggestions = ("What are the main topics?", "What definitions are provided?")
                for column, suggestion in zip(columns, suggestions, strict=True):
                    if column.button(suggestion, width="stretch"):
                        question = suggestion
            else:
                st.markdown("#### Start with a document")
                st.write("Upload a PDF, DOCX, or TXT file from the sidebar to search its contents.")
    for turn in turns:
        render_turn(turn)

    regenerate = False
    if turns:
        controls = st.columns(3)
        if controls[0].button("Regenerate", disabled=not documents):
            regenerate = True
            question = next(turn["text"] for turn in reversed(turns) if turn["role"] == "user")
        if controls[1].button("Clear conversation"):
            turns.clear()
            st.rerun()
        controls[2].download_button("Download Markdown", transcript(turns), "conversation.md", "text/markdown")

    typed = st.chat_input("Ask about your uploaded documents", disabled=not documents, max_chars=2000)
    question = typed or question
    if question and question.strip():
        history = [turn["text"] for turn in turns if turn["role"] == "user"]
        if regenerate:
            history = history[:-1]
        try:
            with st.spinner("Retrieving relevant passages…"):
                result = api("POST", "/query", json={
                    "question": question, "previous_questions": history[-5:], "top_k": top_k,
                    "threshold": threshold, "document_id": selected,
                })
            assistant = {**result, "role": "assistant", "text": result["answer"]}
            if regenerate:
                turns[-1] = assistant
            else:
                turns.extend([{"role": "user", "text": question}, assistant])
            st.rerun()
        except APIError as error:
            st.error(str(error))

with dashboard:
    try:
        stats = api("GET", "/stats")
        columns = st.columns(3)
        columns[0].metric("Documents", stats["documents"], border=True)
        columns[1].metric("Chunks", stats["chunks"], border=True)
        columns[2].metric("Embeddings", stats["embeddings"], border=True)
        st.caption(f"{stats['embedding_model']} · Index {stats['index_status']}")
        for field, label in (("average_retrieval_ms", "Average retrieval"),
                             ("average_response_ms", "Average response")):
            value = stats[field]
            if value is not None:
                st.metric(label, f"{value:.0f} ms")
        if documents:
            st.dataframe([{"Document": doc["name"], "Size (bytes)": doc["size"],
                           "Pages": doc["page_count"], "Chunks": doc["chunk_count"], "Status": "Indexed"}
                          for doc in documents], hide_index=True, width="stretch")
            with st.popover("Clear knowledge base"):
                st.write("Delete every indexed document in this session?")
                if st.button("Delete all documents", type="primary"):
                    api("DELETE", "/knowledge-base")
                    st.rerun()
    except APIError as error:
        st.error(str(error))
