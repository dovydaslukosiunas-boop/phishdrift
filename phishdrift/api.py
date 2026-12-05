"""FastAPI paslauga (R11, R21, R22): URL klasifikavimas tik pagal URL tekstą – URL niekada neatidaromi (R16).
OpenAPI dokumentacija: /docs."""
import os, time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from . import features as F
from .alerts import Alerter, channels_from_env
from .urlutil import normalize_url

class CheckRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4096, description="Tikrinamas URL (tekstas; jis nebus atidarytas)")
    alert: bool = Field(True, description="Siųsti perspėjimą, jei URL įtartinas ir kanalai sukonfigūruoti")

class BatchRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=100)

class CheckResponse(BaseModel):
    url: str
    verdict: str            # malicious | benign | unsupported
    probability: float | None
    threshold: float
    model: str
    trained_at: str
    alert: str = "none"     # sent | deduped | rate_limited | disabled | error | none

def _label(b) -> str:
    return f'{b["model_name"]}/{b["variant"]}' + (("/" + "+".join(b["mal_sources"])) if b.get("mal_sources") else "")

def create_app(model_path: str | None = None, alerter: Alerter | None = None) -> FastAPI:
    app = FastAPI(title="phishdrift", version=__version__,
                  description="URL klasifikavimas (Random Forest / XGBoost, leksiniai požymiai). Tik tekstas, jokių užklausų į tiriamus URL.")
    model_path = model_path or os.environ.get("PHISHDRIFT_MODEL", "models/model.joblib")
    app.state.bundle = None
    if os.path.exists(model_path):
        import joblib
        app.state.bundle = joblib.load(model_path)   # tik savo sukurtas failas
    app.state.alerter = alerter if alerter is not None else Alerter(channels_from_env())
    override = os.environ.get("PHISHDRIFT_THRESHOLD")  # R13: konfigūruojamas slenkstis

    def _bundle():
        if app.state.bundle is None:
            raise HTTPException(503, "Modelis neįkeltas: paleiskite 'python -m phishdrift.cli train'")
        return app.state.bundle

    def _check(raw: str, alert: bool) -> CheckResponse:
        b = _bundle()
        url = normalize_url(raw)
        if url is None:
            raise HTTPException(422, "Netinkamas URL (reikia http:// arba https://)")
        thr = float(override) if override else b["threshold"]
        meta = dict(url=url, threshold=thr, model=_label(b), trained_at=b["trained_at"])
        if b["exclude_ip"] and F.has_ip_host(url):
            return CheckResponse(verdict="unsupported", probability=None, **meta)   # `main` modelis IP URL nevertina
        x = [F.extract(url, b["feature_set"])]
        p = float(b["model"].predict_proba(x)[0, 1])
        malicious = p > thr
        status = "none"
        if malicious and alert:
            status = app.state.alerter.notify(url, p, thr)
        return CheckResponse(verdict="malicious" if malicious else "benign", probability=round(p, 6), alert=status, **meta)

    @app.get("/health")
    def health():
        b = app.state.bundle
        return {"status": "ok" if b else "no_model", "model": (_label(b) if b else None),
                "trained_at": b["trained_at"] if b else None}

    @app.post("/check", response_model=CheckResponse)
    def check(req: CheckRequest):
        return _check(req.url, req.alert)

    @app.post("/check/batch", response_model=list[CheckResponse])
    def check_batch(req: BatchRequest):
        return [_check(u, False) for u in req.urls]     # paketinės užklausos perspėjimų nesiunčia

    return app

def get_app() -> FastAPI:   # uvicorn phishdrift.api:get_app --factory
    return create_app()
