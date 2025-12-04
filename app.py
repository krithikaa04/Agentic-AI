# app.py
import streamlit as st
import re
from utils import load_video_data_vector, get_response_from_query, summarize_text, CHAT_HISTORY

st.set_page_config(page_title="YouTube RAG Assistant", layout="wide")
st.title("🎬 YouTube RAG Q&A (Local Ollama + FAISS)")
st.markdown("Paste a YouTube link, load transcript, then ask questions.")

if "db" not in st.session_state:
    st.session_state.db = None
if "video_url" not in st.session_state:
    st.session_state.video_url = None

# -----------------------------
# Sidebar: Chat History
# -----------------------------
st.sidebar.header("💬 Chat History")

if CHAT_HISTORY:
    for i, (q, a) in enumerate(CHAT_HISTORY, 1):
        with st.sidebar.expander(f"🧾 Q{i}: {q[:40]}{'...' if len(q) > 40 else ''}"):
            st.markdown(f"**Q:** {q}")
            st.markdown(f"**A:** {a}")
else:
    st.sidebar.info("No previous chat history yet.")

# -----------------------------
# Video Loader Section
# -----------------------------
col1, col2 = st.columns([3, 1])

with col1:
    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    load = st.button("🔍 Load Transcript & Index")

with col2:
    st.markdown("*Tips*")
    st.write("- Use videos with captions for fastest results.")
    st.write("- Use 'Summarize' button to get 5-bullet summary.")

if load and url:
    with st.spinner("Loading transcript and building index..."):
        db = load_video_data_vector(url)
        if db:
            st.session_state.db = db
            st.session_state.video_url = url
            st.success("✅ Transcript indexed.")
            vid_match = re.search(r"(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]+)", url)
            if vid_match:
                st.video(f"https://www.youtube.com/watch?v={vid_match.group(1)}")
        else:
            st.error("❌ Failed to load transcript. Check captions and video privacy.")

st.markdown("---")

# -----------------------------
# Question & Answer Section
# -----------------------------
if st.session_state.db:
    st.subheader("Ask a question")
    q = st.text_input("Question", placeholder="What is this video about?")
    colq1, colq2 = st.columns([3, 1])

    with colq2:
        if st.button("Summarize"):
            with st.spinner("Summarizing..."):
                docs = st.session_state.db.similarity_search(" ", k=1)
                if docs:
                    summ = summarize_text(docs[0].page_content)
                    st.markdown("### Summary")
                    st.write(summ)
                else:
                    st.write("No transcript content found.")

    if st.button("Get Answer") and q:
        with st.spinner("Generating..."):
            ans, docs = get_response_from_query(st.session_state.db, q)
            st.markdown("### 🧠 Answer")
            st.info(ans)
            with st.expander("Relevant transcript sections"):
                for i, d in enumerate(docs, 1):
                    st.markdown(f"*Section {i}:*")
                    st.text(d.page_content[:1000] + ("..." if len(d.page_content) > 1000 else ""))
                    st.markdown("---")
else:
    st.info("Load a YouTube video first.")
