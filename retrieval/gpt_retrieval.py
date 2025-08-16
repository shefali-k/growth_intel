# retrieval/gpt_retrieval.py
import os, json
import os, json, math, random, re
from typing import List, Tuple
import pandas as pd
from openai import OpenAI

MODEL = os.environ.get("GI_GPT_RETRIEVAL_MODEL", "gpt-4o-mini")

SYSTEM = """You are a careful retrieval model.
Given a user query and candidate listings, score each candidate for semantic relevance (0-1).
Return ONLY a JSON array: [{"id": <int>, "sim": <float 0-1>, "reason": "<<=12 words>"}]."""

USER_TMPL = """Query: {query}

Candidates:
{candidates}

Consider: neighbourhood/location, room_type, price, availability_365, and any textual hints.
Return ONLY a JSON array. No preface or explanation.
"""

def _require_llm() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set — GPT retrieval requires it.")
    return OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL"))

def _fmt_rows(rows: List[dict]) -> str:
    parts = []
    for r in rows:
        desc = str(r.get("description", ""))[:220].replace("\n", " ")
        am = r.get("amenities", "")
        if isinstance(am, str):
            am_disp = am[:120]
        else:
            am_disp = ", ".join(str(x) for x in am[:6]) if am else ""
        parts.append(
            f"- id:{int(r['id'])} | name:{str(r.get('name',''))[:60]} | "
            f"loc:{str(r.get('neighbourhood',''))[:40]} | room:{str(r.get('room_type',''))[:24]} | "
            f"price:{float(r.get('price',0)):.0f} | avail:{int(r.get('availability_365',0))} | "
            f"amenities:{am_disp} | desc:{desc}"
        )
    return "\n".join(parts)

def _cheap_prefilter(df: pd.DataFrame, query: str, limit: int = 80) -> pd.DataFrame:
    q = [w for w in str(query).lower().split() if len(w) > 2]
    if not q:
        return df.sample(min(limit, len(df)), random_state=42)
    text = (
        df.get("name","").astype(str).str.lower() + " " +
        df.get("description","").astype(str).str.lower() + " " +
        df.get("neighbourhood","").astype(str).str.lower() + " " +
        df.get("room_type","").astype(str).str.lower()
    )
    # m = text.str.contains("|".join(map(pd.regex.escape, q)), regex=True, na=False)
    m = text.str.contains("|".join(map(re.escape, q)), regex=True, na=False)

    sub = df[m]
    if sub.empty:
        sub = df
    if len(sub) > limit:
        sub = sub.sample(limit, random_state=42)
    return sub

def _rank_batch(client: OpenAI, query: str, batch_df: pd.DataFrame) -> List[Tuple[int, float]]:
    payload = _fmt_rows(batch_df.to_dict(orient="records"))
    prompt = USER_TMPL.format(query=query, candidates=payload)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
        temperature=0.1,
    )
    content = resp.choices[0].message.content.strip()
    try:
        arr = json.loads(content)
        return [(int(x["id"]), float(x["sim"])) for x in arr]
    except Exception as e:
        raise RuntimeError(f"GPT retrieval returned non-JSON or bad format: {e}\n---\n{content[:500]}")

def rank_by_gpt(query: str, df: pd.DataFrame, k: int = 50, prefilter_limit: int = 80, batch_size: int = 20) -> pd.DataFrame:
    client = _require_llm()
    work = _cheap_prefilter(df, query, limit=prefilter_limit).copy()
    if work.empty:
        raise RuntimeError("No candidates available for GPT retrieval.")

    scores: dict[int, float] = {}
    for i in range(0, len(work), batch_size):
        batch = work.iloc[i:i+batch_size]
        for _id, sim in _rank_batch(client, query, batch):
            scores[_id] = sim

    work["gpt_sim"] = work["id"].map(scores).fillna(0.0)
    work = work.sort_values("gpt_sim", ascending=False).head(k).copy()
    return work
