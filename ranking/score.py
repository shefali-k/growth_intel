from typing import List, Dict, Any
import os, pickle

MODEL_PATH = os.environ.get("GI_MODEL_PATH", "ranking/model.pkl")

def _rule_score(features: dict) -> float:
    score = 0.0
    score += 0.5 if features.get('has_wifi') else 0.0
    score += 0.5 if features.get('has_pool') else 0.0
    score += 0.2 if features.get('has_kitchen') else 0.0
    score += min(features.get('len_desc', 0) / 500.0, 0.5)
    price = float(features.get('price', 0))
    if 30 <= price <= 200:
        score += 0.3
    return float(score)

def score_and_rank(items: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    model = None
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
        except Exception:
            model = None

    ranked = []
    for it in items:
        feats = it['features']
        if model is not None:
            vec = [[
                float(feats.get('len_desc', 0)),
                float(feats.get('has_wifi', 0)),
                float(feats.get('has_pool', 0)),
                float(feats.get('has_kitchen', 0)),
                float(feats.get('price', 0.0))
            ]]
            try:
                prob = float(model.predict_proba(vec)[0][1])
            except Exception:
                prob = _rule_score(feats)
            score = prob
        else:
            score = _rule_score(feats)

        ranked.append({
            "id": it['id'],
            "name": it['name'],
            "neighbourhood": it['neighbourhood'],
            "price": it['price'],
            "amenities": it['amenities'],
            "score": float(score)
        })

    return sorted(ranked, key=lambda x: x['score'], reverse=True)[:top_k]
