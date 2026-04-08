from fastapi import FastAPI
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict
from typing import List, Union, Optional
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker
import numpy as np

# -----------------------------
# Model loading (once at startup)
# -----------------------------

MODEL_NAME = "all-MiniLM-L6-v2"  # Embedding model
MODEL_PATH = "./models/allMiniLM/all-MiniLM-L6-v2"

RERANK_MODEL_NAME = "BAAI/bge-reranker-base"
RERANK_MODEL_PATH = "./models/reranker/models--BAAI--bge-reranker-base"


model = SentenceTransformer(MODEL_PATH)
EMBEDDING_DIM = model.get_sentence_embedding_dimension()

reranker = FlagReranker(RERANK_MODEL_NAME,cache_dir="./models/reranker", use_fp16=False) # set False if CPU-only


app = FastAPI(title="Weaviate Transformers-Compatible Inference API")


# -----------------------------
# Schemas (OpenAI-style)
# -----------------------------

class EmbeddingRequest(BaseModel):
    text: Union[str, List[str]]
    model: Optional[str]=None

class EmbeddingObject(BaseModel):
    embedding: List[float]
    index: int
    object: str = "embedding"

class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingObject]
    model: str



#####################
class TransformersRequest(BaseModel):
    texts: List[str]
    model_config = ConfigDict(extra="allow")

################

# This is what Weaviate will send in the POST request
class VectorizeRequest(BaseModel):
    texts: List[str]  # <- Must be a list of strings

class VectorizeResponse(BaseModel):
    vectors: List[List[float]]  # <- list of embedding vectors




####################

class RerankRequest(BaseModel):
    query: str
    documents: List[str]


class RerankScore(BaseModel):
    document: str
    score: float


class RerankResponse(BaseModel):
    scores: List[RerankScore]


# -----------------------------
# Health & readiness endpoints
# -----------------------------

@app.get("/.well-known/ready")
def health():
    return {"status":"ok"}

@app.get("/meta")
def meta():
    return {"status":"ok"}



  
# -----------------------------
# Embeddings endpoint
# -----------------------------

@app.post("/openai/embeddings", response_model=EmbeddingResponse)
def openai_embeddings(request: EmbeddingRequest):
    # Normalize input
    if isinstance(request.text, str):
        texts = [request.text]
    else:
        texts = request.text

    # Generate embeddings
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=False
    )

    data = [
        EmbeddingObject(
            embedding= vec.tolist(),
            index=i
        )
        for i, vec in enumerate(vectors)
    ]

    
    return EmbeddingResponse(
        data = data,
        model = MODEL_NAME
    )





@app.post("/vectors", response_model=VectorizeResponse)
def embed(req: VectorizeRequest):
    """
    Receives a list of texts and returns embedding vectors for Weaviate.
    """
    print("REQUEST FROM WEAVIATE:", req)

    vectors = []
    for text in req.texts:
        vec = model.encode(text).tolist()  # Convert numpy array to list
        vectors.append(vec)
    return {"vectors": vectors}




# -----------------------------
# Rerank endpoint
# -----------------------------



@app.post("/rerank", response_model=RerankResponse)
def rerank(request: RerankRequest):
    try:
        query = request.query
        documents = request.documents

        # Handle empty document list (Weaviate may send this)
        if not documents:
            return RerankResponse(scores=[])

        # Prepare (query, document) pairs
        compares = [(query, doc) for doc in documents]

        # Compute scores
        scores = reranker.compute_score(compares)

        # Convert to Python list if needed
        scores_list = scores.tolist() if hasattr(scores, "tolist") else scores

        # Build response
        reranked_results = [
            RerankScore(
                document=doc,
                score=float(scores_list[i])
            )
            for i, doc in enumerate(documents)
        ]

        return RerankResponse(scores=reranked_results)

    except Exception as e:
        print(f"Unhandled error in /rerank: {e}")
        raise HTTPException(status_code=500, detail=str(e))
