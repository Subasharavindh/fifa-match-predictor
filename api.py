"""FastAPI app serving match predictions and a simple static frontend.

Run locally with:
    uvicorn api:app --reload
Then open http://localhost:8000
"""
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model import Predictor

app = FastAPI(title="FIFA Match Predictor")
predictor = Predictor(verbose=False)


class MatchRequest(BaseModel):
    home_team: str
    away_team: str
    neutral: bool = False


@app.get("/api/teams")
def get_teams():
    return {"teams": predictor.teams}


@app.post("/api/predict")
def predict(req: MatchRequest):
    try:
        proba = predictor.predict(req.home_team, req.away_team, req.neutral)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"home_team": req.home_team, "away_team": req.away_team, "probabilities": proba}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
