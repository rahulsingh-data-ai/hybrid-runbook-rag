import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rag import Index, answer, model_selection, ollama_embed

app = FastAPI(title="Runbook evidence search")
embedding_model = os.getenv("EMBED_MODEL")
index = Index(qdrant=os.getenv("VECTOR_STORE") == "qdrant",
              embed=(lambda texts: ollama_embed(texts, embedding_model)) if embedding_model else None)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.post("/ask")
def ask(body: Query):
    model = os.getenv("OPENAI_MODEL") or os.getenv("OLLAMA_MODEL")
    def select(question, hits):
        return model_selection(question, hits, model, "openai" if os.getenv("OPENAI_MODEL") else "ollama")
    try:
        return answer(index, body.question, select if model else None)
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(502, "Model endpoint unavailable or returned invalid output")
