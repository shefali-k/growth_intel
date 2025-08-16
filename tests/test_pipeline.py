from agents.graph import run_pipeline

def test_pipeline_runs():
    out = run_pipeline("pool wifi goa", top_k=2, csv_path="data/sample_airbnb_listings.csv")
    assert isinstance(out, list)
    assert len(out) >= 1
    assert 'message' in out[0]
