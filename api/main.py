from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
from agents.graph import run_pipeline

app = FastAPI(title="Growth Intelligence MVP", version="0.1.0")

class DemoRequest(BaseModel):
    query: str
    top_k: int = 5
    csv_path: Optional[str] = "data/sample_airbnb_listings.csv"

class ProspectOut(BaseModel):
    id: int
    name: str
    neighbourhood: str
    price: float
    amenities: List[str]
    score: float
    message: str

class DemoResponse(BaseModel):
    query: str
    prospects: List[ProspectOut]

@app.post("/demo/run", response_model=DemoResponse)
def demo_run(req: DemoRequest):
    prospects = run_pipeline(req.query, req.top_k, req.csv_path)
    return DemoResponse(query=req.query, prospects=prospects)
