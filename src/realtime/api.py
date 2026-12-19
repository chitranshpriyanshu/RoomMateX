from fastapi import FastAPI, HTTPException
import pandas as pd
from src.data.feature_engine import NUMERIC_COLS, HOBBY_COLS
from src.graph.graph_builder import build_edges
from src.graph.matcher import max_weight_matching

app = FastAPI(title="RoomMateX Matching API")

REQUIRED_COLS = ["gender"] + NUMERIC_COLS + HOBBY_COLS


@app.post("/run_matching/")
def run_matching(data: list[dict], lambda_: float = 1.2, threshold: float = 0.4):
    if not data:
        raise HTTPException(status_code=400, detail="Input data must be a non-empty list of student records.")

    df = pd.DataFrame(data).reset_index(drop=True)
    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required columns: {missing}")

    edges = build_edges(df, lambda_=lambda_, threshold=threshold)
    matches = max_weight_matching(edges)

    matched_nodes = {int(n) for pair in matches for n in pair}
    unmatched = [int(i) for i in df.index if int(i) not in matched_nodes]

    return {
        "matches": [[int(a), int(b)] for a, b in matches],
        "unmatched": unmatched,
    }
