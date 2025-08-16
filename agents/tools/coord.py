import os
from typing import Dict, Any
from openai import OpenAI

SYSTEM = """You are a coordination agent for growth intelligence.
Decide which tools to call and in what order to maximize quality while controlling cost/latency.
Prefer: (1) ML pre-score → (2) optional LLM re-rank on top-K when query is ambiguous or high-value."""
def decide(next_state: Dict[str, Any]) -> Dict[str, Any]:
    # Simple heuristic + LLM optional consult
    # If GI_COORD_USE_LLM=1, ask model whether to re-rank with LLM.
    if os.environ.get("GI_COORD_USE_LLM","0") != "1":
        next_state["use_llm_rerank"] = True if next_state.get("top_k", 5) <= 10 else False
        return next_state
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"),
                    base_url=os.environ.get("OPENAI_BASE_URL"))
    q = next_state.get("query","")
    msg = f"Query: {q}\nTopK: {next_state.get('top_k',5)}\nSuggest llm_rerank? (yes/no) and brief reason."
    resp = client.chat.completions.create(
        model=os.environ.get("GI_LLM_MODEL","gpt-4o-mini"),
        messages=[{"role":"system","content":SYSTEM},
                  {"role":"user","content":msg}],
        temperature=0
    )
    text = resp.choices[0].message.content.lower()
    next_state["use_llm_rerank"] = "yes" in text
    next_state["coord_note"] = text[:200]
    return next_state
