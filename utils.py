import os
import json
import logging
from typing import List, Tuple, Optional
from urllib.parse import urlparse, parse_qs
import re

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama
from youtube_transcript_api import YouTubeTranscriptApi


# -----------------------------
# Configuration
# -----------------------------
CACHE_DIR = "cache"
FAISS_DIR = "faiss_index"
CHAT_HISTORY_FILE = os.path.join(CACHE_DIR, "chat_history.json")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(FAISS_DIR, exist_ok=True)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Load .env if present
load_dotenv()

# LLM: pick a CPU-friendly model you pulled with Ollama
llm = Ollama(model=os.getenv("OLLAMA_MODEL", "gemma:2b"), temperature=0.2)

# Embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------
# Chat History Management
# -----------------------------
CHAT_HISTORY: List[Tuple[str, str]] = []


def save_chat_history():
    """Persist chat history to JSON."""
    try:
        with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(CHAT_HISTORY, f, ensure_ascii=False, indent=2)
        logger.info(f"Chat history saved ({len(CHAT_HISTORY)} entries).")
    except Exception as e:
        logger.error(f"Error saving chat history: {e}")


def load_chat_history():
    """Load chat history from disk."""
    global CHAT_HISTORY
    if os.path.exists(CHAT_HISTORY_FILE):
        try:
            with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
                CHAT_HISTORY = json.load(f)
            logger.info(f"Loaded chat history ({len(CHAT_HISTORY)} entries).")
        except Exception as e:
            logger.warning(f"Could not load chat history: {e}")
            CHAT_HISTORY = []


# Load chat history on startup
load_chat_history()


# -----------------------------
# Helpers: video id, cache
# -----------------------------
def extract_video_id(url: str) -> Optional[str]:
    try:
        parsed = urlparse(url)
        if parsed.netloc == "youtu.be":
            return parsed.path.strip("/")
        if parsed.netloc in ["youtube.com", "www.youtube.com"]:
            q = parse_qs(parsed.query)
            if "v" in q:
                return q["v"][0]
            if "/shorts/" in parsed.path:
                return parsed.path.split("/shorts/")[1].split("?")[0]
            if "/embed/" in parsed.path:
                return parsed.path.split("/embed/")[1].split("?")[0]
        m = re.search(r"(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]+)", url)
        if m:
            return m.group(1)
    except Exception as e:
        logger.error(f"Error parsing URL: {e}")
    return None


def cache_transcript_path(video_id: str) -> str:
    return os.path.join(CACHE_DIR, f"{video_id}.json")


def cache_transcript(video_id: str, transcript_data):
    """Save transcript data as JSON, converting any custom objects."""
    path = cache_transcript_path(video_id)

    try:
        # If the API returned a FetchedTranscript object, convert it
        if not isinstance(transcript_data, list):
            # Try to call .to_dict() if available
            if hasattr(transcript_data, "to_dict"):
                transcript_data = transcript_data.to_dict()
            # Or if it has a 'fetch' or 'translated_transcript' attribute
            elif hasattr(transcript_data, "_translated_transcript"):
                transcript_data = transcript_data._translated_transcript
            else:
                # As a last resort, iterate through transcript_data
                transcript_data = [vars(item) for item in transcript_data]

        # If still not JSON-serializable (like a list of objects)
        cleaned = []
        for item in transcript_data:
            if isinstance(item, dict):
                cleaned.append(item)
            else:
                cleaned.append(vars(item))

        with open(path, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, ensure_ascii=False, indent=2)

        logger.info(f"Transcript cached successfully at {path}")
    except Exception as e:
        logger.error(f"Failed to cache transcript: {e}")



def load_cached_transcript(video_id: str):
    path = cache_transcript_path(video_id)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


# -----------------------------
# Custom YouTube Loader
# -----------------------------
class CustomYouTubeLoader:
    def __init__(self, video_id: str):
        self.video_id = video_id

    def load_raw_transcript(self):
        """Fetch or load cached transcript."""
        cached = load_cached_transcript(self.video_id)
        if cached:
            logger.info("Using cached transcript")
            return cached

        try:
            try:
                transcript_data = YouTubeTranscriptApi.fetch(self.video_id)
            except TypeError:
                transcript_data = YouTubeTranscriptApi().fetch(self.video_id)

            if not transcript_data:
                raise ValueError("No transcript returned")

            cache_transcript(self.video_id, transcript_data)
            return transcript_data
        except Exception as e:
            logger.error(f"Error fetching transcript: {e}")
            raise

    def load(self) -> List[Document]:
        """Convert transcript into LangChain documents."""
        raw = self.load_raw_transcript()

        def text_of(item):
            if isinstance(item, dict):
                return item.get("text", "")
            return getattr(item, "text", "")

        def start_of(item):
            if isinstance(item, dict):
                return item.get("start", None)
            return getattr(item, "start", None)

        lines = []
        for seg in raw:
            start = start_of(seg)
            txt = text_of(seg).strip()
            if start is not None:
                lines.append(f"[{start:.2f}s] {txt}")
            else:
                lines.append(txt)

        full_text = "\n".join(lines).strip()
        metadata = {"video_id": self.video_id, "source": f"https://www.youtube.com/watch?v={self.video_id}"}
        return [Document(page_content=full_text, metadata=metadata)]


# -----------------------------
# FAISS save/load helpers
# -----------------------------
def faiss_path_for_video(video_id: str) -> str:
    return os.path.join(FAISS_DIR, video_id)


def save_faiss_index(db: FAISS, video_id: str):
    path = faiss_path_for_video(video_id)
    os.makedirs(path, exist_ok=True)
    db.save_local(path)
    logger.info(f"💾 FAISS index saved at {path}")


def load_faiss_index(video_id: str) -> Optional[FAISS]:
    path = faiss_path_for_video(video_id)
    if not os.path.exists(path):
        return None
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        db = FAISS.load_local(path, embeddings)
        logger.info(f"Loaded FAISS index from {path}")
        return db
    except Exception as e:
        logger.error(f"Failed to load FAISS index: {e}")
        return None


# -----------------------------
# Main pipeline: load + index
# -----------------------------
def load_video_data_vector(url: str, rebuild: bool = False) -> Optional[FAISS]:
    """Load transcript, build or load FAISS vector store."""
    video_id = extract_video_id(url)
    if not video_id:
        logger.error("Invalid YouTube URL")
        return None

    if not rebuild:
        db = load_faiss_index(video_id)
        if db:
            return db

    try:
        loader = CustomYouTubeLoader(video_id)
        docs = loader.load()
        if not docs:
            logger.error("No docs returned from loader")
            return None

        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        split_docs = splitter.split_documents(docs)

        db = FAISS.from_documents(split_docs, embeddings)

        save_faiss_index(db, video_id)
        logger.info("FAISS vector store created successfully.")
        return db

    except Exception as e:
        logger.error(f"Error creating FAISS store: {e}")
        return None


# -----------------------------
# Chat + Query
# -----------------------------
def get_response_from_query(db: FAISS, query: str, k: int = 4, include_memory: bool = True) -> Tuple[str, List[Document]]:
    """Query FAISS and get LLM response with chat memory."""
    try:
        docs = db.similarity_search(query, k=k)
        context = " ".join([d.page_content for d in docs])

        memory = ""
        if include_memory and CHAT_HISTORY:
            last_turns = CHAT_HISTORY[-3:]
            mem_text = "\n".join([f"Q: {q}\nA: {a}" for q, a in last_turns])
            memory = f"Conversation history:\n{mem_text}\n\n"

        prompt_t = (
            memory
            + "You are a helpful assistant. Use the context below to answer truthfully. "
            "If the answer is not found, say 'I’m not sure based on the video.'\n\n"
            "Context:\n{docs}\n\nQuestion:\n{question}\n\nAnswer:"
        )

        prompt = PromptTemplate(input_variables=["docs", "question"], template=prompt_t)
        chain = prompt | llm
        out = chain.invoke({"docs": context[:4000], "question": query})

        if isinstance(out, str):
            answer = out.strip()
        elif hasattr(out, "content"):
            answer = out.content.strip()
        else:
            answer = str(out).strip()

        CHAT_HISTORY.append((query, answer))
        save_chat_history()  # persist after every Q&A

        return answer, docs

    except Exception as e:
        logger.error(f"Response generation error: {e}")
        return f"Error: {e}", []
def summarize_text(text: str) -> str:
    """Generate a 5-bullet summary of the given text."""
    try:
        prompt_t = (
            "Summarize the following text into 5 concise bullet points:\n\n"
            "{text}\n\nSummary:\n-"
        )
        prompt = PromptTemplate(input_variables=["text"], template=prompt_t)
        chain = prompt | llm
        out = chain.invoke({"text": text[:4000]})

        if isinstance(out, str):
            summary = out.strip()
        elif hasattr(out, "content"):
            summary = out.content.strip()
        else:
            summary = str(out).strip()

        return summary
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        return f"Error: {e}"
