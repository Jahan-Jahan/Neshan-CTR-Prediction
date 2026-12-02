"""Tiny client for the running service: one prediction, its feedback, then the stats.

    uvicorn serve.app:app --port 8000        # in another terminal
    python scripts/demo_client.py            # needs: pip install httpx
"""
import httpx

BASE_URL = "http://127.0.0.1:8000"

with httpx.Client(base_url=BASE_URL) as c:
    r = c.post("/predict", json={"query": "رستوران", "point_id": 770, "lat": 35.70, "lon": 51.40,
                                 "time": "2025-05-01T12:30:00", "search_id": "demo1"})
    print("predict :", r.json())
    print("feedback:", c.post("/feedback", json={"search_id": "demo1", "clicked": True}).json())
    print("stats   :", c.get("/stats").json())
