# agents/tools/schema_adapter.py
import pandas as pd
import re

PRICE_RE = re.compile(r"[\$€£,]")

def parse_price(val):
    try:
        if pd.isna(val):
            return 0.0
        s = str(val)
        s = PRICE_RE.sub("", s)
        return float(s)
    except Exception:
        try:
            return float(val)
        except Exception:
            return 0.0

def _safe_str(x) -> str:
    return "" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x)

def _synth_amenities(row) -> str:
    """
    Kaggle dataset lacks real amenities. We synthesize a small list from room_type and simple heuristics.
    Stored as a JSON-ish list string to match downstream parsing.
    """
    am = []
    room_type = _safe_str(row.get("room_type")).lower()
    if "entire" in room_type:
        am += ["Kitchen", "Wifi"]
    elif "private" in room_type:
        am += ["Wifi"]
    else:
        am += ["Basic amenities"]

    # Price-based proxy signals
    price = parse_price(row.get("price", 0))
    if price >= 150:
        am += ["Pool", "Air conditioning"]
    elif price >= 80:
        am += ["Air conditioning"]

    # Reviews-based proxy
    try:
        rev = float(row.get("number_of_reviews", 0) or 0)
        if rev >= 50:
            am += ["Washer"]
    except Exception:
        pass

    # De-dup and cap
    uniq = []
    for a in am:
        if a not in uniq:
            uniq.append(a)
    return "[" + ", ".join(f'"{a}"' for a in uniq[:8]) + "]"

def _synth_description(row) -> str:
    """
    Build a short description string for retrieval/ranking/outreach.
    """
    name = _safe_str(row.get("name"))
    nb = _safe_str(row.get("neighbourhood")) or _safe_str(row.get("neighbourhood_group"))
    rt = _safe_str(row.get("room_type"))
    price = parse_price(row.get("price", 0))
    nights = row.get("minimum_nights", "")
    try:
        nights = int(float(nights)) if str(nights).strip() != "" else ""
    except Exception:
        nights = ""
    revs = row.get("number_of_reviews", "")
    avail = row.get("availability_365", "")
    bits = [
        name or "Listing",
        f"in {nb}" if nb else "",
        f"({rt})" if rt else "",
        f"~ ${price:.0f}/night" if price else "",
        f"min {nights} nights" if nights else "",
        f"{int(float(revs))} reviews" if str(revs).strip() != "" else "",
        f"{int(float(avail))} days available" if str(avail).strip() != "" else "",
    ]
    return " ".join(b for b in bits if b).strip()

def load_listings_csv(csv_path: str) -> pd.DataFrame:
    """
    Normalize InsideAirbnb/Kaggle-style CSVs to:
    id, name, neighbourhood, room_type, price, availability_365, amenities, description
    Specifically supports the Kaggle 'Airbnb Dataset' (Ashish Jangra) schema.
    """
    df = pd.read_csv(csv_path, low_memory=False)
    cols = {c.lower(): c for c in df.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None

    id_col = pick("id", "listing_id")
    name_col = pick("name", "listing_name")
    neigh_col = pick("neighbourhood", "neighbourhood_cleansed", "neighbourhood_group", "neighbourhood_group_cleansed")
    room_type_col = pick("room_type")
    price_col = pick("price")
    avail_col = pick("availability_365")
    # Kaggle often has: minimum_nights, number_of_reviews, reviews_per_month, last_review
    min_nights_col = pick("minimum_nights")
    num_reviews_col = pick("number_of_reviews")
    rpm_col = pick("reviews_per_month")
    last_review_col = pick("last_review")

    out = pd.DataFrame()
    out["id"] = df[id_col] if id_col else range(len(df))
    out["name"] = df[name_col] if name_col else ""
    out["neighbourhood"] = df[neigh_col] if neigh_col else ""
    out["room_type"] = df[room_type_col] if room_type_col else ""
    out["price"] = df[price_col].apply(parse_price) if price_col else 0.0
    out["availability_365"] = pd.to_numeric(df[avail_col], errors="coerce").fillna(0).astype(int) if avail_col else 0

    # Keep useful original fields for synthesis
    out["_minimum_nights"] = df[min_nights_col] if min_nights_col else 0
    out["_number_of_reviews"] = df[num_reviews_col] if num_reviews_col else 0
    out["_reviews_per_month"] = df[rpm_col] if rpm_col else 0
    out["_last_review"] = df[last_review_col] if last_review_col else ""

    # Synth fields used by pipeline downstream
    out["amenities"] = out.apply(_synth_amenities, axis=1)
    out["description"] = out.apply(_synth_description, axis=1)

    return out
