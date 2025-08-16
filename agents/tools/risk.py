from typing import List, Dict, Any

def filter_risky(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Simple risk filter: drop listings that are extremely cheap or missing descriptions
    safe = []
    for it in items:
        if it['price'] <= 0:
            continue
        if len((it.get('description') or '').strip()) < 10:
            continue
        safe.append(it)
    return safe
