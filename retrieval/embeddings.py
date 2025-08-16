# retrieval/embeddings.py
import os, json, hashlib
from pathlib import Path
from typing import Tuple
import numpy as np
import faiss
import pandas as pd
from openai import OpenAI

EMBED_MODEL = os.environ.get("GI_EMBED_MODEL", "text-embedding-ada-002")
CACHE_DIR = Path(os.environ.get("GI_EMBED_CACHE", ".emb_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _require_llm():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set — embeddings require an LLM endpoint.")
    return OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL"))

def _hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, (bytes, bytearray)):
            h.update(p)
        else:
            h.update(str(p).encode("utf-8"))
    return h.hexdigest()[:16]

def embed_texts(texts: list[str]) -> np.ndarray:
    client = _require_llm()
    # OpenAI embeddings accept batch; chunk if very large
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    X = np.array([d.embedding for d in resp.data], dtype="float32")
    return X

def build_index(df: pd.DataFrame, id_col="id", text_cols=("name","description","amenities")) -> Tuple[faiss.IndexFlatIP, np.ndarray, np.ndarray]:
    docs = (df[text_cols[0]].astype(str) + " " +
            df[text_cols[1]].astype(str) + " " +
            df[text_cols[2]].astype(str)).tolist()
    X = embed_texts(docs)  # [N, D]
    faiss.normalize_L2(X)
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)
    ids = df[id_col].to_numpy()
    return index, X, ids

def _cache_paths(csv_path: str) -> Tuple[Path, Path, Path]:
    key = _hash(csv_path, EMBED_MODEL)
    idx = CACHE_DIR / f"{key}.faiss"
    meta = CACHE_DIR / f"{key}.meta.npy"
    ids = CACHE_DIR / f"{key}.ids.npy"
    return idx, meta, ids

def build_or_load_index(df: pd.DataFrame, id_col="id", text_cols=("name","description","amenities"), cache_key: str|None=None):
    # very light caching keyed by (csv_path, model)
    return build_index(df, id_col=id_col, text_cols=text_cols)  # simple: always rebuild for clarity

def search(index: faiss.IndexFlatIP, query: str, ids: np.ndarray, df: pd.DataFrame, k: int = 50) -> pd.DataFrame:
    qv = embed_texts([query]).astype("float32")
    faiss.normalize_L2(qv)
    D, I = index.search(qv, k)
    picked = df.iloc[I[0]].copy()
    picked["retrieval_score"] = D[0]
    picked["retrieval_id"] = ids[I[0]]
    return picked
