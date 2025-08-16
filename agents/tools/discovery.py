import pandas as pd
from typing import List
from agents.models import Prospect
from agents.tools.schema_adapter import load_listings_csv

def _parse_amenities(x):
    s = str(x).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    parts = [p.strip().strip('"\'') for p in s.split(",") if p.strip()]
    return parts[:20]

def discover_candidates(query: str, csv_path: str) -> List[Prospect]:
    df = load_listings_csv(csv_path)

    am_text = df.get('amenities', '').astype(str).str.lower()
    text = (df.get('name','').astype(str) + ' ' +
            df.get('description','').astype(str) + ' ' + am_text).str.lower()

    q = str(query).lower()
    words = [w for w in q.split() if len(w) > 2]
    mask = text.str.contains('|'.join(words), regex=True, na=False) if words else text.notna()

    sub = df[mask].copy()
    if sub.empty:
        sub = df.sample(n=min(20, len(df)), random_state=42).copy()

    prospects = []
    for _, row in sub.iterrows():
        prospects.append(Prospect(
            id = int(row.get('id', 0)),
            name = str(row.get('name','')),
            neighbourhood = str(row.get('neighbourhood','')),
            price = float(row.get('price', 0.0)),
            amenities = _parse_amenities(row.get('amenities', '[]')),
            description = str(row.get('description',''))
        ))
    return prospects
