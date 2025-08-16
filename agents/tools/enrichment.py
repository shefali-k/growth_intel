# agents/tools/enrichment.py
from typing import List
from agents.graph import Prospect

def _safe_int(x, default=0):
    try:
        return int(float(x))
    except Exception:
        return default

def enrich_candidates(candidates: List[Prospect]) -> List[dict]:
    enriched = []
    for c in candidates:
        desc = (c.description or '').lower()
        ams = [a.lower() for a in c.amenities]
        # Feature set uses Kaggle columns synthesized/available:
        # len_desc, has_wifi/pool/kitchen (from synthetics), price,
        # proxy quality: number_of_reviews, availability_365, room_type buckets
        has_wifi = int(any('wifi' in a for a in ams) or 'wifi' in desc)
        has_pool = int(any('pool' in a for a in ams) or 'pool' in desc)
        has_kitchen = int(any('kitchen' in a for a in ams) or 'kitchen' in desc)
        room_type = (c.__dict__.get('room_type') or '').lower()  # may not be in Prospect; safe-guard
        rt_entire = int('entire' in room_type)
        rt_private = int('private' in room_type)

        features = {
            "len_desc": len(desc),
            "has_wifi": has_wifi,
            "has_pool": has_pool,
            "has_kitchen": has_kitchen,
            "price": float(c.price),
            "rt_entire": rt_entire,
            "rt_private": rt_private,
            # allow pipeline to pass through extra numeric hints if present on object
            "availability": _safe_int(getattr(c, 'availability_365', 0)),
        }
        enriched.append({
            "id": c.id,
            "name": c.name,
            "neighbourhood": c.neighbourhood,
            "price": c.price,
            "amenities": c.amenities,
            "description": c.description,
            "features": features
        })
    return enriched
