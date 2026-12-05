"""Galutinio modelio mokymas ir išsaugojimas (R5, R13, R15) – naudojamas API paslaugos (R11)."""
import os
from datetime import datetime, timezone

import numpy as np

from . import features as F
from . import evaluate as E

def train_from_rows(rows, out_path, variant="main", model_name="xgb", seed=42, n_est=300, target_fpr=0.01, mal_sources=None):
    """variant 'main': tik URL su domenu (be IP), registruoto domeno požymiai; 'host': serverio požymiai (su subdomenais);
    'all': visi URL, visi požymiai.
    Modelis mokomas ankstyvesniais 80 % duomenų (pagal laiką), slenkstis parenkamas pagal vėlyviausius 20 % (R13)."""
    import joblib, sklearn, xgboost
    D = E.prepare_arrays(rows, seed, mal_sources)   # mal_sources pvz. ["openphish"] – tik phishing kaip kenkėjiška klasė
    fs = {"main": "domain_only", "host": "host_only", "all": "full"}[variant]
    mask = np.ones(len(D["y"]), bool) if variant == "all" else ~D["is_ip"]
    sel = np.where(mask)[0]
    X = np.array([F.extract(D["urls"][i], fs) for i in sel])
    y, order = D["y"][sel], D["ts"][sel]
    model, thr = E.fit_with_threshold(model_name, X, y, order, seed, n_est, target_fpr)
    bundle = dict(model=model, threshold=float(thr), feature_set=fs, variant=variant, exclude_ip=(variant != "all"),
                  model_name=model_name, mal_sources=list(mal_sources) if mal_sources else None, trained_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  n_rows=int(len(sel)), n_malicious=int(y.sum()), target_fpr=target_fpr, seed=seed,
                  scikit_learn=sklearn.__version__, xgboost=xgboost.__version__)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    joblib.dump(bundle, out_path)
    return bundle
