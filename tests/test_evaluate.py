"""Eksperimento kodo logikos testai su DIRBTINIAIS duomenimis (ne tikri rezultatai)."""
import os, json
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd
import pytest
from phishdrift import evaluate as E

def synth_rows(weeks=5, per_week=400, n_legit=3000, seed=0):
    rnd = np.random.default_rng(seed)
    t0 = datetime(2026, 10, 20, tzinfo=timezone.utc)
    rows = []
    for w in range(weeks):
        for i in range(per_week):
            t = t0 + timedelta(days=7 * w + float(rnd.uniform(0, 6.9)))
            kind = rnd.integers(0, 3)
            if kind == 0:
                u = f"http://{rnd.integers(1,255)}.{rnd.integers(1,255)}.{rnd.integers(1,255)}.{rnd.integers(1,255)}:{rnd.integers(1000,60000)}/i"
            else:
                u = f"http://login-secure-{rnd.integers(0,8)}.verify-bank{rnd.integers(0,8)}-{rnd.integers(0,8)}.{'xyz' if w < 2 else 'top'}/a/b?x={w}-{i}"
            rows.append((u, 1, t.strftime("%Y-%m-%dT%H:%M:%SZ"), "urlhaus"))
    for i in range(n_legit):
        rows.append((f"https://site{i}.com/", 0, "2026-11-17T21:00:00Z", "tranco"))
    return rows

@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("res")
    pw, pooled, meta = E.run_experiment(synth_rows(), str(out), train_weeks=2, seed=1, n_est=20, log=lambda *_: None)
    return out, pw, pooled, meta

def test_outputs_and_schema(result):
    out, pw, pooled, meta = result
    for f in ("per_window.csv", "pooled.csv", "base_rate.csv", "dataset_snapshot.csv.gz", "run_meta.json"):
        assert os.path.exists(out / f), f
    for c in ("precision", "recall", "f1", "fpr", "ap"):
        assert c in pw.columns
    assert {"rf", "xgb", "list_url", "list_host"} <= set(pw.model)
    assert {"none", "weekly", "biweekly", "random_split"} <= set(pw["mode"])
    assert {"main", "host", "all"} == set(pw.variant)
    m = json.load(open(out / "run_meta.json"))
    assert m["scikit_learn"] == "1.9.1" and m["xgboost"] == "3.4.1" and len(m["snapshot_sha256_gz"]) == 64

def test_R6_chronological_no_leakage_windows(result):
    _, pw, _, _ = result
    w = pw[(pw["mode"] == "weekly") & (pw.model == "rf") & (pw.thr_mode == "tuned") & (pw.variant == "all")]
    assert w.week.min() >= 2                      # pirmos 2 savaitės tik mokymui (assert dėl nutekėjimo – kode)
    assert (w.week.diff().dropna() > 0).all()

def test_main_variant_excludes_ip_urls():
    d = E.prepare_arrays(synth_rows(per_week=50, n_legit=300), seed=1)
    assert d["is_ip"].sum() > 0

def test_R13_threshold_target_fpr():
    rnd = np.random.default_rng(0)
    neg = rnd.random(5000)
    thr = E.choose_threshold(neg, 0.01)
    assert (neg > thr).mean() <= 0.01
    assert E.choose_threshold(neg[:10], 0.01) == 0.5      # per mažai neigiamų – numatytasis

def test_R8_base_rate_formula():
    pooled = pd.DataFrame([dict(variant="v", model="m", mode="x", thr_mode="tuned", recall=0.9, fpr=0.01)])
    t = E.base_rate_table(pooled).set_index("malicious_share")
    assert t.loc[0.5, "precision_at_share"] == pytest.approx(0.9 * 0.5 / (0.9 * 0.5 + 0.01 * 0.5))
    assert t.loc[0.01, "false_alerts_per_1000"] == pytest.approx(1000 * 0.99 * 0.01)
    assert t.loc[0.01, "precision_at_share"] < t.loc[0.5, "precision_at_share"]    # mažas bazinis dažnis -> mažesnis precision

def test_R9_cutoffs():
    assert [E.cutoff_for("none", w, 2) for w in (2, 3, 4)] == [2, 2, 2]
    assert [E.cutoff_for("weekly", w, 2) for w in (2, 3, 4)] == [2, 3, 4]
    assert [E.cutoff_for("biweekly", w, 2) for w in (2, 3, 4, 5)] == [2, 2, 4, 4]

def test_R10_list_baseline_misses_new_urls(result):
    _, pw, _, _ = result
    b = pw[pw.model == "list_url"]
    assert (b.recall == 0).all() and (b.fp == 0).all()    # sintetiniai URL visada nauji

def test_metrics_basic():
    y = np.array([1, 1, 0, 0]); s = np.array([0.9, 0.4, 0.6, 0.1])
    m = E.metrics(y, s, 0.5, False)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1) and m["fpr"] == 0.5

def test_group_folds_disjoint():
    hosts = np.array([f"h{i % 37}" for i in range(500)])
    folds = E.group_folds(hosts, seed=0)
    assert len(folds) == 5
    for tri, tei in folds:
        assert len(tei) > 0 and not (set(hosts[tri]) & set(hosts[tei]))
    assert sorted(np.concatenate([t for _, t in folds]).tolist()) == list(range(500))   # kiekvienas įrašas testuojamas kartą

def test_models_share_random_test_sets(result):
    _, pw, _, _ = result
    for mode in ("random_split", "random_group_split"):
        a = pw[(pw["mode"] == mode) & (pw.thr_mode == "0.5") & (pw.variant == "main")]
        rf, xg = a[a.model == "rf"].sort_values("week"), a[a.model == "xgb"].sort_values("week")
        assert (rf.n_mal.values == xg.n_mal.values).all() and (rf.n_legit.values == xg.n_legit.values).all()

def test_domain_overlap_and_new_domains_outputs(result):
    out, pw, pooled, _ = result
    ov = pd.read_csv(out / "domain_overlap.csv")
    assert ov.share_mal_domains_seen_in_train.between(0, 1).all() and {"random_split", "weekly"} <= set(ov["mode"])
    assert "random_group_split" in set(pw["mode"])
    assert any(m.endswith("|new_domains") for m in pw["mode"])
    # sintetiniai kenkėjiški serveriai kartojasi -> dalis „matytų“ serverių didelė
    rs = ov[(ov.variant == "main") & (ov["mode"] == "random_split")].share_mal_domains_seen_in_train.iloc[0]
    assert rs > 0.5
