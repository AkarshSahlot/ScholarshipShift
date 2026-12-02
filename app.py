import hashlib
import os
import re
import uuid
from typing import List, Dict

import chromadb
import fitz  # PyMuPDF
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai

st.set_page_config(page_title="ScholarshipSift | Document RAG", page_icon="📚", layout="wide")

st.title("📚 ScholarshipSift")
st.caption("Ask questions about scholarship and fellowship PDFs. Answers are grounded in your documents and include page references.")

@st.cache_resource
def load_embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def get_chroma_client():
    return chromadb.Client()

def extract_pages(uploaded_files) -> List[Dict]:
    pages = []
    for file in uploaded_files:
        raw = file.getvalue()
        doc_hash = hashlib.sha256(raw).hexdigest()[:12]
        try:
            pdf = fitz.open(stream=raw, filetype="pdf")
        except Exception as exc:
            st.warning(f"Could not open {file.name}: {exc}")
            continue
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "text": text,
                    "source": file.name,
                    "page": page_num,
                    "doc_id": doc_hash
                })
    return pages

def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Simple recursive-style splitter that prefers paragraph and sentence boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    separators = ["\n\n", ". ", "; ", " "]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            cut = -1
            window = text[start:end]
            for sep in separators:
                pos = window.rfind(sep)
                if pos > chunk_size * 0.55:
                    cut = start + pos + len(sep)
                    break
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def build_index(uploaded_files, collection):
    pages = extract_pages(uploaded_files)
    documents, metadatas, ids = [], [], []
    for page in pages:
        for idx, chunk in enumerate(split_text(page["text"])):
            documents.append(chunk)
            metadatas.append({
                "source": page["source"],
                "page": page["page"],
                "doc_id": page["doc_id"]
            })
            ids.append(f'{page["doc_id"]}-{page["page"]}-{idx}-{uuid.uuid4().hex[:6]}')
    if not documents:
        return 0
    embedder = load_embedder()
    vectors = embedder.encode(documents, normalize_embeddings=True).tolist()
    # Chroma accepts batches; batching avoids oversized requests for large uploads.
    for start in range(0, len(documents), 128):
        end = start + 128
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=vectors[start:end]
        )
    return len(documents)

def retrieve(question: str, collection, top_k: int = 4):
    embedder = load_embedder()
    query_vector = embedder.encode([question], normalize_embeddings=True).tolist()
    result = collection.query(
        query_embeddings=query_vector,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    return [
        {"text": d, "metadata": m, "distance": dist}
        for d, m, dist in zip(docs, metas, distances)
    ]

def generate_answer(question: str, retrieved: List[Dict], api_key: str):
    context_parts = []
    for i, item in enumerate(retrieved, start=1):
        meta = item["metadata"]
        context_parts.append(
            f"[Source {i}: {meta['source']}, page {meta['page']}]\n{item['text']}"
        )
    context = "\n\n".join(context_parts)
    prompt = f"""You are ScholarshipSift, a careful document question-answering assistant.

Answer the user's question using ONLY the CONTEXT below.
Rules:
1. If the context does not contain enough information, say: "I couldn't find that information in the uploaded documents."
2. Do not invent eligibility rules, dates, amounts, or requirements.
3. Cite factual claims using the source labels exactly, e.g. [Source 1].
4. If sources disagree, explain the disagreement and cite both.
5. Be concise and use bullets when useful.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text or "The model returned an empty response."

# Keep a separate collection for this browser session.
if "collection_name" not in st.session_state:
    st.session_state.collection_name = "scholarshipsift_" + uuid.uuid4().hex[:12]
    st.session_state.indexed = False
    st.session_state.chunk_count = 0
    st.session_state.collection = get_chroma_client().create_collection(
        name=st.session_state.collection_name,
        metadata={"hnsw:space": "cosine"}
    )

with st.sidebar:
    st.header("Setup")
    configured_key = os.getenv("GEMINI_API_KEY", "")
    try:
        configured_key = configured_key or st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input(
        "Gemini API key",
        value=configured_key,
        type="password",
        help="Get a key from Google AI Studio. It is used only for answer generation."
    )
    st.markdown("---")
    st.write("**How it works**")
    st.write("PDF → text extraction → chunks → embeddings → ChromaDB → retrieval → Gemini answer")
    st.caption("The embedding model runs locally. Your question and retrieved passages are sent to Gemini when you ask a question.")

st.subheader("1. Upload scholarship documents")
uploaded_files = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

col1, col2 = st.columns([1, 3])
with col1:
    index_clicked = st.button("Build / rebuild knowledge base", type="primary", disabled=not uploaded_files)
with col2:
    st.caption("Upload PDFs, then build the index. Rebuilding starts a fresh index for this session.")

if index_clicked:
    # Create a fresh collection so rebuilding does not leave stale chunks.
    client = get_chroma_client()
    try:
        client.delete_collection(st.session_state.collection_name)
    except Exception:
        pass
    st.session_state.collection_name = "scholarshipsift_" + uuid.uuid4().hex[:12]
    st.session_state.collection = client.create_collection(
        name=st.session_state.collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    with st.spinner("Extracting PDFs, creating chunks and generating embeddings..."):
        count = build_index(uploaded_files, st.session_state.collection)
    st.session_state.chunk_count = count
    st.session_state.indexed = count > 0
    if count:
        st.success(f"Knowledge base ready: indexed {count} text chunks from your PDFs.")
    else:
        st.error("No readable text was found. The PDFs may be scanned images; OCR is not included in this version.")

if st.session_state.indexed:
    st.success(f"Knowledge base loaded — {st.session_state.chunk_count} chunks indexed.")
    st.subheader("2. Ask a question")
    question = st.text_input(
        "Your question",
        placeholder="e.g. What documents are required to apply?"
    )
    if st.button("Ask ScholarshipSift", disabled=not question.strip()):
        if not api_key:
            st.error("Add your Gemini API key in the sidebar before asking a question.")
        else:
            with st.spinner("Searching documents and generating an answer..."):
                matches = retrieve(question, st.session_state.collection, top_k=4)
                if not matches:
                    st.warning("No relevant passages were found.")
                else:
                    try:
                        answer = generate_answer(question, matches, api_key)
                        st.markdown("### Answer")
                        st.write(answer)
                        with st.expander("Retrieved passages (what the answer was based on)"):
                            for i, match in enumerate(matches, start=1):
                                meta = match["metadata"]
                                st.markdown(f"**Source {i}: {meta['source']} — page {meta['page']}**")
                                st.write(match["text"])
                                st.caption(f"Cosine distance: {match['distance']:.4f}")
                    except Exception as exc:
                        st.error(f"Answer generation failed: {exc}")
                        st.info("Check your Gemini API key, internet connection and model availability.")

st.markdown("---")
st.caption("Prototype limitations: text-based PDFs only (no OCR for scanned pages); semantic retrieval only; citations refer to the retrieved PDF pages. Validate important scholarship decisions against the original documents.")
