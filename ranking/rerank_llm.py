# ranking/rerank_llm.py
import os, json
from typing import List, Dict
from openai import OpenAI

RUBRIC = """
You are evaluating prospects (potential short-term rental hosts) for 'Host Fit'.
For each prospect, return a JSON array of objects: [{"id": <int>, "rerank": <float 0-10>, "reason": "<short>"}].
Scoring criteria (0–10):
1) Location & demand signal (implicit from description/amenities/price).
2) Amenities match to query intent.
3) Professionalism (description richness).
Be concise in reasons (<=20 words). Only output the JSON array, nothing else.
"""

def _require_env():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set; LLM ranking requires it.")
    # allow custom endpoint (vLLM / compatible) via OPENAI_BASE_URL
    return OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL")
    )

def rerank_llm(query: str, items: List[Dict]) -> List[Dict]:
    """
    Forces an LLM re-rank of the given items. No fallback.
    Expects items with keys: id, name, neighbourhood, price, amenities, and optionally features.len_desc.
    Returns the same items with a 'llm_rerank' float attached (0-10).
    """
    client = _require_env()
    model = os.environ.get("GI_LLM_MODEL", "gpt-4o-mini")

    # Compact context for the model
    context = [{
        "id": int(it["id"]),
        "name": it["name"],
        "neighbourhood": it["neighbourhood"],
        "price": float(it["price"]),
        "amenities": it["amenities"][:5] if isinstance(it.get("amenities"), list) else it.get("amenities"),
        "desc_len": int(it.get("features", {}).get("len_desc", 0)),
    } for it in items]

    prompt = f"Query: {query}\nProspects:\n{json.dumps(context, ensure_ascii=False)}\n\n{RUBRIC}".strip()

    print(f"[ReRank] Calling LLM model={model} for {len(items)} items")
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a careful evaluator."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    content = resp.choices[0].message.content.strip()
    
    # Debug: print the raw content for troubleshooting
    print(f"[ReRank] Raw LLM response: {repr(content)}")

    try:
        # Try to extract JSON from the response in case there's extra text
        content_clean = content.strip()
        
        # Look for JSON array pattern
        start_idx = content_clean.find('[')
        end_idx = content_clean.rfind(']')
        
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = content_clean[start_idx:end_idx + 1]
            parsed = json.loads(json_str)
        else:
            # Fallback to direct parsing
            parsed = json.loads(content_clean)
            
        scores = {int(x["id"]): float(x["rerank"]) for x in parsed}
    except Exception as e:
        # Hard fail: no fallback by design
        raise RuntimeError(f"LLM re-rank returned non-JSON or unexpected format: {e}\n---\n{content[:500]}")

    out = []
    for it in items:
        it2 = dict(it)
        it2["llm_rerank"] = float(scores.get(int(it["id"]), 0.0))
        out.append(it2)
    return out
