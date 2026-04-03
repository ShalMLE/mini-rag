import os
from typing import List, Tuple
import numpy as np
import faiss
from pypdf import PdfReader

# -------------------------
# Embedding Function (Fallback to Local)
# -------------------------
def get_embedding(text: str) -> List[float]:
    """
    Returns a fake embedding vector for testing purposes.
    You can replace this with real OpenAI API calls when quota is available.
    """
    # Example: deterministic pseudo-random vector based on text hash
    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    return rng.random(1536).astype('float32').tolist()  # 1536-dim embedding

# -------------------------
# Load PDF/Text Documents
# -------------------------
def load_documents(folder_path: str) -> List[Tuple[str, str]]:
    """
    Returns a list of tuples: (text, source_file)
    """
    documents = []
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if filename.endswith(".pdf"):
            try:
                reader = PdfReader(filepath)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                if text.strip():  # ignore empty PDFs
                    documents.append((text, filename))
            except Exception as e:
                print(f"Error reading {filename}: {e}")
        elif filename.endswith(".txt"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read()
                if text.strip():  # ignore empty files
                    documents.append((text, filename))
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    return documents

# -------------------------
# Create FAISS Vector Store
# -------------------------
def create_vector_store(documents: List[Tuple[str, str]]):
    """
    documents: List of (text, source_file)
    Returns FAISS index, list of sources, and vector embeddings
    """
    # If documents are just strings, create dummy filenames
    if all(isinstance(doc, str) for doc in documents):
        documents = [(doc, f"doc_{i}") for i, doc in enumerate(documents)]

    texts = [doc[0] for doc in documents]
    sources = [doc[1] for doc in documents]

    # Compute embeddings (fake / cached)
    vectors = [get_embedding(text) for text in texts]
    vectors = np.array(vectors).astype('float32')

    # Create FAISS index
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    # Save locally for testing / faster reloads
    np.save("vectors.npy", vectors)
    np.save("sources.npy", sources)

    return index, sources, vectors

# -------------------------
# Load FAISS Store From Cache
# -------------------------
def load_vector_store_from_cache():
    if os.path.exists("vectors.npy") and os.path.exists("sources.npy"):
        vectors = np.load("vectors.npy")
        sources = list(np.load("sources.npy", allow_pickle=True))
        dimension = vectors.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(vectors)
        return index, sources, vectors
    else:
        raise FileNotFoundError("Cached embeddings not found. Run create_vector_store first.")

# -------------------------
# Retrieve Top K Documents
# -------------------------
def retrieve(query: str, index, sources, vectors, top_k: int = 3):
    query_vector = np.array([get_embedding(query)]).astype('float32')
    distances, indices = index.search(query_vector, top_k)

    retrieved_sources = []
    for idx in indices[0]:
        if idx < len(sources):
            retrieved_sources.append(sources[idx])

    return retrieved_sources

# -------------------------
# Generate Answer (Dummy)
# -------------------------
def generate_answer(query: str, context_texts: List[str]) -> str:
    """
    Returns a dummy answer for testing without OpenAI API.
    You can replace this with OpenAI chat completions later.
    """
    context = "\n\n".join(context_texts)
    answer = f"[DUMMY ANSWER] Based on {len(context_texts)} documents: {query}"
    return answer