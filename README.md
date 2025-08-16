# Multi-Agent Growth Intelligence (Portfolio MVP)

This repository is a **portfolio-ready MVP** for a **Multi-Agent AI Growth Intelligence** system.
It uses a Kaggle-style Airbnb listings dataset (CSV) to simulate discovering prospects, enriching
profiles, ranking them, and drafting **personalized outreach** messages.

> **Why it exists:** For senior AI/ML roles (e.g., Airbnb CRM Engineering), this shows you can design
> and implement **agentic workflows**, **retrieval + ranking**, and **AI to business impact**.

## Quick Start

### 1) Setup (Python 3.10+ recommended)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Data
A synthetic Kaggle-style CSV is included at `data/sample_airbnb_listings.csv`.
You can replace it with any Kaggle/Inside-Airbnb listings CSV. Minimal expected columns:

- `id, name, host_id, host_name, neighbourhood_group, neighbourhood, latitude, longitude, room_type, price, availability_365, amenities, description`

### 3) Train ranker (optional; falls back to rule-based if model missing)
```bash
python ranking/train.py --csv data/sample_airbnb_listings.csv --model_path ranking/model.pkl
```

### 4) Run API
```bash
uvicorn api.main:app --reload --port 8000
```
- **Endpoint:** `POST /demo/run`
- **Body example:**
```json
{"query":"Find new hosts in Goa with pool and wifi", "top_k": 3}
```

### 5) Demo CLI (one-liner)
```bash
python demo.py --query "Find new hosts in Goa with pool and wifi" --top_k 3
```

---

## Architecture (MVP)

```
[Seed Query] → [Discovery Agent] → [Enrichment Agent] → [Risk Agent] 
    → [Ranker] → [Outreach Agent] → [Draft Messages + Scores]
```

- **Discovery:** loads/culls candidates from CSV (city/amenity filters).
- **Enrichment:** parses amenities/description, computes features.
- **Risk:** simple rules (e.g., skip extremely low availability).
- **Ranker:** scikit-learn model (if trained) or rule-based score.
- **Outreach:** template-based personalized messages (can plug LLM later).

## Notes
- Keep it ethical: use public/open data; avoid PII.
- You can plug in OpenAI/HF LLMs in `agents/outreach.py` by setting env vars.

## Next Steps (suggested)
- Real vector search over descriptions (FAISS) to match query intent.
- Add online feedback loop: capture replies → re-train ranker.
- A/B message variants + bandit allocation.
- Dockerfile + Compose for one-command startup.
