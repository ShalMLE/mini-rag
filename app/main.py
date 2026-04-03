from fastapi import FastAPI
from pydantic import BaseModel
from app.rag_pipeline import load_vector_store_from_cache, retrieve, generate_answer

app = FastAPI()

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

# Example endpoint
@app.post("/ask")   # ✅ This is POST, not GET
def ask(request: QueryRequest):
    index, sources, vectors = load_vector_store_from_cache()
    retrieved = retrieve(request.query, index, sources, vectors, top_k=request.top_k)
    answer = generate_answer(request.query, retrieved)
    return {"answer": answer, "sources": retrieved}