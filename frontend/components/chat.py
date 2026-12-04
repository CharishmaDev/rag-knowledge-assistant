import re

import streamlit as st


def render_turn(turn: dict) -> None:
    with st.chat_message(turn["role"]):
        if turn["role"] == "user":
            st.text(turn["text"])
            return
        if turn["mode"] == "generated":
            # Disable Markdown media embeds while retaining formatting and citations.
            st.markdown(turn["text"].replace("![", "！["), unsafe_allow_html=False)
        else:
            st.write(turn["text"])
        if turn.get("sources"):
            st.caption(f"Passages retrieved in {turn['retrieval_ms']:.0f} ms. Similarity measures query–passage alignment.")
        for number, source in enumerate(turn.get("sources", []), 1):
            page = f" · page {source['page']}" if source["page"] is not None else ""
            # Expander labels support Markdown. Escape punctuation in user filenames.
            name = re.sub(r"([^\w\s])", r"\\\1", source["name"])
            with st.expander(f"[{number}] {name}{page} · {source['score']:.3f} similarity"):
                st.text(source["text"])
                st.caption(f"Chunk ID · {source['id']}")
        with st.popover("Copy answer"):
            st.code(turn["text"], language=None)


def transcript(turns: list[dict]) -> str:
    blocks = []
    for turn in turns:
        blocks.append(f"## {turn['role'].title()}\n\n{turn['text']}")
        for number, source in enumerate(turn.get("sources", []), 1):
            page = f", page {source['page']}" if source["page"] is not None else ""
            blocks.append(f"[{number}] {source['name']}{page} ({source['id']})\n\n{source['text']}")
    return "\n\n".join(blocks)
