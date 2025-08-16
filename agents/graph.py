# agents/graph.py
import os
from typing import List, Dict, Any, Optional
from agents.models import Prospect

# --- Required LLM env ---
def _require_llm_env():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError("OPENAI_API_KEY not set — LLM is required for retrieval, re-rank, and outreach.")
    return True

# --- Data loading / normalization ---
from agents.tools.schema_adapter import load_listings_csv

# --- Retrieval via GPT-4o/mini (no embeddings API, no fallback) ---
from retrieval.gpt_retrieval import rank_by_gpt

# --- Classic pipeline steps (non-LLM) ---
from agents.tools.enrichment import enrich_candidates
from agents.tools.risk import filter_risky
from ranking.score import score_and_rank  # used to form a candidate pool for LLM re-rank

# --- LLM-only components (no fallbacks) ---
from ranking.rerank_llm import rerank_llm
from agents.tools.outreach_llm import llm_draft_message




def _parse_amenities(x: Any) -> List[str]:
    s = str(x).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    return [p.strip().strip('"\'') for p in s.split(",") if p.strip()][:20]


def _to_prospects_from_df(df) -> List[Prospect]:
    items: List[Prospect] = []
    for _, row in df.iterrows():
        items.append(Prospect(
            id=int(row.get("id", 0)),
            name=str(row.get("name", "")),
            neighbourhood=str(row.get("neighbourhood", "")),
            price=float(row.get("price", 0.0)),
            amenities=_parse_amenities(row.get("amenities", "[]")),
            description=str(row.get("description", "")),
        ))
    return items


def run_pipeline(
    query: str,
    top_k: int = 5,
    csv_path: str = "data/sample_airbnb_listings.csv"
) -> List[Dict[str, Any]]:
    """
    Strict LLM-first pipeline (no fallbacks):
      1) Discovery: GPT retrieval over normalized CSV (rank_by_gpt)
      2) Enrichment
      3) Risk filter
      4) Scoring: ML pre-score (widened) → mandatory LLM re-rank on top-K'
      5) Outreach: mandatory LLM drafting
    """
    _require_llm_env()
    model_retrieval = os.environ.get("GI_GPT_RETRIEVAL_MODEL", "gpt-4o-mini")
    model_rerank = os.environ.get("GI_LLM_MODEL", "gpt-4o-mini")
    print(f"[Graph] LLM mode ON | Retrieval={model_retrieval} | ReRank={model_rerank}")

    # 1) Discovery (GPT retrieval — NO fallback)
    df_norm = load_listings_csv(csv_path)
    picked_df = rank_by_gpt(query, df_norm, k=max(50, top_k * 5))
    candidates: List[Prospect] = _to_prospects_from_df(picked_df)
    print(f"[Graph] GPT retrieval candidates: {len(candidates)}")

    # 2) Enrichment
    enriched = enrich_candidates(candidates)

    # 3) Risk filtering
    safe = filter_risky(enriched)
    print(f"[Graph] Safe after risk filter: {len(safe)}")

    # 4) ML pre-score to form pool (cheap baseline), then mandatory LLM re-rank
    widened_k = max(top_k * 3, 30)
    prelim = score_and_rank(safe, top_k=widened_k)   # keeps 'score' (ML) for reference
    pool_k = max(10, top_k)
    print(f"[Graph] Re-ranking with LLM on top {pool_k} → final top {top_k}")
    llm_stage = rerank_llm(query, prelim[:pool_k])   # must add 'llm_rerank'
    if not all("llm_rerank" in it for it in llm_stage):
        raise RuntimeError("LLM re-rank did not annotate items with 'llm_rerank'.")

    ranked = sorted(llm_stage, key=lambda x: x["llm_rerank"], reverse=True)[:top_k]

    # 5) Outreach (LLM only)
    out: List[Dict[str, Any]] = []
    for r in ranked:
        msg = llm_draft_message(r["name"], r["neighbourhood"], r["amenities"], r["name"])
        out.append({
            "id": int(r["id"]),
            "name": r["name"],
            "neighbourhood": r["neighbourhood"],
            "price": float(r["price"]),
            "amenities": r["amenities"],
            "score": float(r.get("score", 0.0)),       # ML pre-score (for comparison)
            "llm_rerank": float(r["llm_rerank"]),
            "message": msg,
            "message_source": "llm",
        })
    return out
