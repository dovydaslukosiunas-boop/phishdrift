"""Mokymas ir vertinimas (R5–R10, R13, R15).

Eksperimento schema
-------------------
* Laikas: kenkėjiškiems URL – šaltinio data (URLhaus dateadded) arba mūsų first_seen. Legitimūs (Tranco) laiko
  neturi, todėl jiems priskiriamas atsitiktinis laikas kenkėjiškų URL laikotarpyje (sėkla fiksuota) – RIBOTUMAS.
* Savaitiniai langai skaičiuojami nuo anksčiausio kenkėjiško URL. Pirmosios `train_weeks` savaitės – pradinis mokymas,
  likusios – testo langai.
* Perapmokymo režimai (R9): none / weekly / biweekly. Modelis visada mokomas tik ankstesniais langais.
* Slenkstis (R13): modelis mokomas ankstyvesniais 80 % mokymo duomenų (pagal laiką), slenkstis parenkamas pagal
  vėlyviausius 20 %, kad validacijos FPR ≤ tikslinis. Rodomi ir slenkstis 0,5, ir parinktas.
* Atsitiktiniai padalijimai (70/30 ir 5 dalių kryžminė patikra pagal serverius) sudaromi vieną kartą kiekvienam variantui,
  todėl RF ir XGBoost vertinami toje pačioje testo imtyje.
* Variantai: "main" – tik URL su domenu (be IP) ir tik registruoto domeno požymiai (vienodi abiem klasėms); "host" – ta pati imtis,
  bet serverio (su subdomenais) požymiai; "all" – visi URL ir visi požymiai. "host" ir "all" rodo šaltinio šališkumo poveikį.
* „Nematytas“ = registruotas domenas, kurio nebuvo mokyme (griežčiau nei tik serveris).
* Bazė (R10): ar URL / serveris jau buvo matytas ankstesniuose kenkėjiškų URL languose.
"""
import argparse, gzip, hashlib, json, os, platform, sys
from datetime import datetime, timezone
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from . import features as F

WEEK = 7 * 86400
MODES = {"none": None, "weekly": 1, "biweekly": 2}
BASE_RATES = (0.5, 0.1, 0.01)   # R8: 1:1, 1:10, 1:100 (kenkėjiškų dalis)

def parse_ts(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()

# ---------------- duomenys ----------------
def prepare_arrays(rows, seed: int, mal_sources=None):
    if mal_sources:
        rows = [r for r in rows if r[1] == 0 or r[3] in mal_sources]
    urls = [r[0] for r in rows]
    y = np.array([r[1] for r in rows], dtype=int)
    ts = np.array([parse_ts(r[2]) for r in rows], dtype=float)
    src = np.array([r[3] for r in rows])
    mal = y == 1
    if mal.sum() == 0 or (~mal).sum() == 0:
        raise ValueError("Reikia abiejų klasių")
    t0, tmax = ts[mal].min(), ts[mal].max()
    rng = np.random.default_rng(seed)
    ts = ts.copy()
    ts[~mal] = rng.uniform(t0, tmax, size=(~mal).sum())      # legitimiems laiko nėra – atsitiktinis
    week = ((ts - t0) // WEEK).astype(int)
    return {"urls": urls, "y": y, "ts": ts, "week": week, "src": src, "t0": t0, "tmax": tmax,
            "is_ip": np.array([F.has_ip_host(u) for u in urls])}

# ---------------- modeliai ----------------
def make_model(name: str, seed: int, n_est: int, y):
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=n_est, class_weight="balanced_subsample", min_samples_leaf=2,
                                      n_jobs=-1, random_state=seed)
    if name == "xgb":
        from xgboost import XGBClassifier
        pos, neg = max(int((y == 1).sum()), 1), max(int((y == 0).sum()), 1)
        return XGBClassifier(n_estimators=n_est, max_depth=6, learning_rate=0.1, tree_method="hist",
                             scale_pos_weight=neg / pos, n_jobs=-1, random_state=seed, eval_metric="logloss")
    raise ValueError(name)

def choose_threshold(neg_scores, target_fpr: float, min_neg: int = 50) -> float:
    """R13: mažiausias slenkstis, kurį viršija ne daugiau kaip target_fpr neigiamų (legitimių) validacijos įrašų."""
    if len(neg_scores) < min_neg:
        return 0.5
    return float(np.quantile(neg_scores, 1 - target_fpr, method="higher"))

def fit_with_threshold(name, X, y, order_key, seed, n_est, target_fpr):
    idx = np.argsort(order_key, kind="stable")
    cut = int(0.8 * len(idx))
    tr, va = idx[:cut], idx[cut:]
    model = make_model(name, seed, n_est, y[tr]).fit(X[tr], y[tr])
    neg = model.predict_proba(X[va][y[va] == 0])[:, 1] if (y[va] == 0).any() else np.array([])
    return model, choose_threshold(neg, target_fpr)

# ---------------- metrikos ----------------
def metrics(y, score, thr, strict):
    from sklearn.metrics import average_precision_score
    pred = (score > thr) if strict else (score >= thr)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    ap = float(average_precision_score(y, score)) if len(set(y.tolist())) == 2 else float("nan")
    return dict(precision=p, recall=r, f1=f1, fpr=fpr, ap=ap, tp=tp, fp=fp, fn=fn, tn=tn)

def base_rate_table(pooled: pd.DataFrame) -> pd.DataFrame:
    """R8: precision ir tikėtini klaidingi perspėjimai 1000 URL kitiems bazinio dažnio scenarijams.
    Prielaida: išmatuoti recall ir FPR išlieka tie patys (legitimų imtis – Tranco, neatspindi realaus srauto)."""
    out = []
    for _, r in pooled.iterrows():
        for pi in BASE_RATES:
            den = r["recall"] * pi + r["fpr"] * (1 - pi)
            out.append({**{k: r[k] for k in ("variant", "model", "mode", "thr_mode", "recall", "fpr")},
                        "malicious_share": pi, "precision_at_share": (r["recall"] * pi / den) if den > 0 else float("nan"),
                        "false_alerts_per_1000": 1000 * (1 - pi) * r["fpr"]})
    return pd.DataFrame(out)

def counts_to_metrics(tp, fp, fn, tn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=p, recall=r, f1=(2 * p * r / (p + r) if p + r else 0.0),
                fpr=(fp / (fp + tn) if fp + tn else float("nan")), ap=float("nan"), tp=tp, fp=fp, fn=fn, tn=tn)

def group_folds(groups, seed, n_splits=5):
    """5 dalių kryžminė patikra pagal grupes (serverius): grupė niekada nėra ir mokyme, ir teste.
    Grąžina [(mokymo indeksai, testo indeksai)] (indeksai – į `groups` masyvą)."""
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(groups)), groups=groups))

def cutoff_for(mode: str, week: int, train_weeks: int) -> int:
    k = MODES[mode]
    return train_weeks if k is None else train_weeks + k * ((week - train_weeks) // k)

# ---------------- eksperimentas ----------------
def run_experiment(rows, out_dir, train_weeks=2, seed=42, n_est=200, target_fpr=0.01, min_mal=50, min_legit=50,
                   mal_sources=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    D = prepare_arrays(rows, seed, mal_sources)
    y, ts, week, urls = D["y"], D["ts"], D["week"], D["urls"]
    t0 = D["t0"]
    variants = {"main": (~D["is_ip"], "domain_only"), "host": (~D["is_ip"], "host_only"), "all": (np.ones(len(y), bool), "full")}
    Xcache = {}
    def X_for(fs):
        if fs not in Xcache:
            log(f"požymiai ({fs}) {len(urls)} URL ...")
            Xcache[fs] = np.array([F.extract(u, fs) for u in urls])
        return Xcache[fs]

    recs, pooled_scores, overlap = [], {}, []
    rng = np.random.default_rng(seed)
    hostn = np.array([urlsplit(u).hostname or "" for u in urls])
    doms = np.array([F.registered_domain(h) for h in hostn])   # grupės ir „nematytų“ vertinimas – pagal registruotą domeną
    for vname, (mask, fs) in variants.items():
        sel = np.where(mask)[0]
        X = X_for(fs)
        weeks_all = sorted(set(week[sel].tolist()))
        test_weeks = []
        for w in weeks_all:
            if w < train_weeks:
                continue
            iw = sel[week[sel] == w]
            nm, nl = int((y[iw] == 1).sum()), int((y[iw] == 0).sum())
            if nm >= min_mal and nl >= min_legit:
                test_weeks.append((w, iw, nm, nl))
            else:
                log(f"[{vname}] savaitė {w} praleista (kenkėjiški={nm}, legitimūs={nl})")
        dom_cache = {}
        # visi atsitiktiniai padalijimai – vieną kartą kiekvienam variantui, kad modeliai būtų vertinami toje pačioje imtyje
        split_rng = np.random.default_rng(seed + 1)
        perm = split_rng.permutation(sel)
        ntest = int(0.3 * len(perm))
        rs_te, rs_tr = perm[:ntest], perm[ntest:]
        rs_order = split_rng.random(len(rs_tr))
        gfolds = group_folds(doms[sel], seed)
        g_orders = [split_rng.random(len(tri)) for tri, _ in gfolds]
        partial_last = (D["tmax"] - t0) < (max(weeks_all) + 1) * WEEK if weeks_all else False
        for mname in ("rf", "xgb"):
            fits = {}
            def get_fit(c):
                if c not in fits:
                    tr = sel[week[sel] < c]
                    if len(set(y[tr].tolist())) < 2 or len(tr) < 200:
                        fits[c] = None
                    else:
                        fits[c] = (tr,) + fit_with_threshold(mname, X[tr], y[tr], ts[tr], seed, n_est, target_fpr)
                        log(f"[{vname}/{mname}] apmokyta iki savaitės {c} (n={len(tr)}, slenkstis={fits[c][2]:.4f})")
                return fits[c]
            for mode in MODES:
                acc = {"0.5": ([], []), "tuned": ([], [])}
                for w, iw, nm, nl in test_weeks:
                    c = cutoff_for(mode, w, train_weeks)
                    fit = get_fit(c)
                    if fit is None:
                        continue
                    tr, model, thr = fit
                    if c not in dom_cache:
                        dom_cache[c] = np.array(sorted(set(doms[tr].tolist())))
                    trd = dom_cache[c]
                    # R6 patikra: mokymo duomenys visada ankstesni už testo langą
                    assert ts[tr].max() < t0 + c * WEEK <= ts[iw].min(), "laiko nutekėjimas"
                    s = model.predict_proba(X[iw])[:, 1]
                    for tm, (t_, strict) in {"0.5": (0.5, False), "tuned": (thr, True)}.items():
                        recs.append(dict(variant=vname, model=mname, mode=mode, thr_mode=tm, week=w, n_mal=nm, n_legit=nl,
                                         threshold=t_, partial=bool(partial_last and w == max(weeks_all)),
                                         **metrics(y[iw], s, t_, strict)))
                        acc[tm][0].append(y[iw]); acc[tm][1].append(s)
                    # serveriai, kurių mokyme nebuvo (tikras apibendrinimas, ne serverių „įsiminimas“)
                    new = ~np.isin(doms[iw], trd)
                    ynew = y[iw][new]
                    if (ynew == 1).sum() >= min_mal and (ynew == 0).sum() >= min_legit:
                        for tm, (t_, strict) in {"0.5": (0.5, False), "tuned": (thr, True)}.items():
                            recs.append(dict(variant=vname, model=mname, mode=f"{mode}|new_domains", thr_mode=tm, week=w,
                                             n_mal=int((ynew == 1).sum()), n_legit=int((ynew == 0).sum()), threshold=t_, partial=False,
                                             **metrics(ynew, s[new][:], t_, strict)))
                    if mname == "rf" and mode in ("none", "weekly"):
                        mal_d = doms[iw][y[iw] == 1]
                        overlap.append(dict(variant=vname, mode=mode, week=w, cutoff=c, n_mal=nm,
                                            share_mal_domains_seen_in_train=float(np.isin(mal_d, trd).mean())))
                    pooled_scores.setdefault((vname, mname, mode), ([], []))
                    pooled_scores[(vname, mname, mode)][0].append(y[iw]); pooled_scores[(vname, mname, mode)][1].append(s)
                    pooled_scores.setdefault((vname, mname, mode, "thr"), {})[w] = thr
            # atsitiktinis padalijimas (R6): ta pati imtis visiems modeliams (padalijimai sudaryti prieš modelių ciklą)
            model, thr = fit_with_threshold(mname, X[rs_tr], y[rs_tr], rs_order, seed, n_est, target_fpr)
            s = model.predict_proba(X[rs_te])[:, 1]
            for tm, (t_, strict) in {"0.5": (0.5, False), "tuned": (thr, True)}.items():
                recs.append(dict(variant=vname, model=mname, mode="random_split", thr_mode=tm, week=-1,
                                 n_mal=int((y[rs_te] == 1).sum()), n_legit=int((y[rs_te] == 0).sum()), threshold=t_, partial=False,
                                 **metrics(y[rs_te], s, t_, strict)))
            pooled_scores[(vname, mname, "random_split")] = ([y[rs_te]], [s])
            if mname == "rf":
                overlap.append(dict(variant=vname, mode="random_split", week=-1, cutoff=-1, n_mal=int((y[rs_te] == 1).sum()),
                                    share_mal_domains_seen_in_train=float(np.isin(doms[rs_te][y[rs_te] == 1], doms[rs_tr]).mean())))
            # 5 dalių kryžminė patikra pagal serverius: tas pats serveris niekada nėra ir mokyme, ir teste
            gy, gs_all = [], []
            for k, (tri, tei) in enumerate(gfolds):
                gtr, gte = sel[tri], sel[tei]
                gmodel, gthr = fit_with_threshold(mname, X[gtr], y[gtr], g_orders[k], seed, n_est, target_fpr)
                gs = gmodel.predict_proba(X[gte])[:, 1]
                gy.append(y[gte]); gs_all.append(gs)
                for tm, (t_, strict) in {"0.5": (0.5, False), "tuned": (gthr, True)}.items():
                    recs.append(dict(variant=vname, model=mname, mode="random_group_split", thr_mode=tm, week=-1 - k,
                                     n_mal=int((y[gte] == 1).sum()), n_legit=int((y[gte] == 0).sum()), threshold=t_, partial=False,
                                     **metrics(y[gte], gs, t_, strict)))
            pooled_scores[(vname, mname, "random_group_split")] = (gy, gs_all)
        # R10: sąrašo bazė (URL / serveris jau matytas ankstesniuose kenkėjiškų URL languose)
        for w, iw, nm, nl in test_weeks:
            prev = sel[(week[sel] < w) & (y[sel] == 1)]
            seen_u, seen_h, seen_d = set(np.array(urls)[prev].tolist()), set(hostn[prev].tolist()), set(doms[prev].tolist())
            for bname, seen, keyarr in (("list_url", seen_u, np.array(urls)), ("list_host", seen_h, hostn), ("list_domain", seen_d, doms)):
                pred = np.array([k in seen for k in keyarr[iw]], dtype=float)
                recs.append(dict(variant=vname, model=bname, mode="weekly", thr_mode="list", week=w, n_mal=nm, n_legit=nl,
                                 threshold=0.5, partial=False, **metrics(y[iw], pred, 0.5, False)))

    per_window = pd.DataFrame(recs)
    per_window.to_csv(os.path.join(out_dir, "per_window.csv"), index=False)

    # apibendrinti (sujungti visi testo langai) rodikliai
    pooled = []
    for key, val in pooled_scores.items():
        if len(key) == 4:
            continue
        v, m, mode = key
        yy, ss = np.concatenate(val[0]), np.concatenate(val[1])
        for tm in ("0.5", "tuned"):
            if tm == "0.5":
                t_, strict = 0.5, False
                met = metrics(yy, ss, t_, strict)
            else:
                if mode == "random_split":
                    t_ = float(per_window[(per_window.variant == v) & (per_window.model == m) & (per_window["mode"] == mode) & (per_window.thr_mode == "tuned")].threshold.iloc[0])
                    met = metrics(yy, ss, t_, True)
                else:  # kiekvieno lango slenkstis skirtingas – sujungiame langų skaičius
                    sub = per_window[(per_window.variant == v) & (per_window.model == m) & (per_window["mode"] == mode) & (per_window.thr_mode == "tuned")]
                    tp, fp, fn, tn = (int(sub[c].sum()) for c in ("tp", "fp", "fn", "tn"))
                    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
                    met = dict(precision=p, recall=r, f1=(2 * p * r / (p + r) if p + r else 0.0),
                               fpr=(fp / (fp + tn) if fp + tn else float("nan")), ap=float("nan"), tp=tp, fp=fp, fn=fn, tn=tn)
                    t_ = float(sub.threshold.mean())
            pooled.append(dict(variant=v, model=m, mode=mode, thr_mode=tm, threshold=t_, n=len(yy), **met))
    nh = per_window[per_window["mode"].str.endswith("|new_domains")]
    for (v, m, mode, tm), sub in nh.groupby(["variant", "model", "mode", "thr_mode"]):
        c4 = [int(sub[c].sum()) for c in ("tp", "fp", "fn", "tn")]
        pooled.append(dict(variant=v, model=m, mode=mode, thr_mode=tm, threshold=float(sub.threshold.mean()), n=sum(c4),
                           **counts_to_metrics(*c4)))
    for (v, m) in {(r["variant"], r["model"]) for r in recs if r["model"].startswith("list")}:
        sub = per_window[(per_window.variant == v) & (per_window.model == m)]
        tp, fp, fn, tn = (int(sub[c].sum()) for c in ("tp", "fp", "fn", "tn"))
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        pooled.append(dict(variant=v, model=m, mode="weekly", thr_mode="list", threshold=0.5, n=tp + fp + fn + tn,
                           precision=p, recall=r, f1=(2 * p * r / (p + r) if p + r else 0.0),
                           fpr=(fp / (fp + tn) if fp + tn else float("nan")), ap=float("nan"), tp=tp, fp=fp, fn=fn, tn=tn))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(os.path.join(out_dir, "pooled.csv"), index=False)
    pd.DataFrame(overlap).to_csv(os.path.join(out_dir, "domain_overlap.csv"), index=False)
    base_rate_table(pooled[pooled.thr_mode != "list"]).to_csv(os.path.join(out_dir, "base_rate.csv"), index=False)

    # R15: atkuriamumas – versijos, sėkla, duomenų kopija ir jos maišos reikšmė
    import sklearn, xgboost
    snap = os.path.join(out_dir, "dataset_snapshot.csv.gz")
    with gzip.open(snap, "wt", encoding="utf-8") as f:
        f.write("url\tlabel\ttime\tsource\n")
        for r in sorted(rows, key=lambda r: (r[2], r[0])):
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\n")
    h = hashlib.sha256(open(snap, "rb").read()).hexdigest()
    meta = dict(created=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), seed=seed, n_estimators=n_est,
                target_fpr=target_fpr, train_weeks=train_weeks, mal_sources=mal_sources, n_rows=len(rows),
                n_malicious=int(y.sum()), n_legit=int((y == 0).sum()), python=sys.version.split()[0], platform=platform.platform(),
                scikit_learn=sklearn.__version__, xgboost=xgboost.__version__, numpy=np.__version__, pandas=pd.__version__,
                snapshot_sha256_gz=h, t0=datetime.fromtimestamp(t0, timezone.utc).strftime("%Y-%m-%d"),
                tmax=datetime.fromtimestamp(D["tmax"], timezone.utc).strftime("%Y-%m-%d"))
    json.dump(meta, open(os.path.join(out_dir, "run_meta.json"), "w"), indent=2)
    _plots(per_window, pooled_scores, y, out_dir)
    return per_window, pooled, meta

def _plots(per_window, pooled_scores, y, out_dir):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve
    except ImportError:
        return
    sub = per_window[(per_window.thr_mode == "tuned") & (per_window["mode"].isin(MODES))]
    for metric in ("f1", "fpr", "recall"):
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
        for ax, v in zip(axes, ("main", "host", "all")):
            for (m, mode), g in sub[sub.variant == v].groupby(["model", "mode"]):
                ax.plot(g.week, g[metric], marker="o", label=f"{m}/{mode}")
            ax.set_title(f"variantas: {v}"); ax.set_xlabel("testo savaitė"); ax.grid(alpha=.3)
        axes[0].set_ylabel(metric.upper()); axes[-1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{metric}_by_week.png"), dpi=150); plt.close(fig)
    for v in ("main", "host", "all"):
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for m in ("rf", "xgb"):
            for mode, ls in (("none", "-"), ("random_split", "--")):
                k = (v, m, mode)
                if k in pooled_scores:
                    yy, ss = np.concatenate(pooled_scores[k][0]), np.concatenate(pooled_scores[k][1])
                    p, r, _ = precision_recall_curve(yy, ss); ax.plot(r, p, ls, label=f"{m}/{mode}")
        ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title(f"PR kreivės ({v})"); ax.legend(fontsize=7); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"pr_{v}.png"), dpi=150); plt.close(fig)

def main(argv=None):
    from .config import Config
    from .prepare import build_dataset
    ap = argparse.ArgumentParser(prog="phishdrift.evaluate")
    ap.add_argument("--out", default="results")
    ap.add_argument("--train-weeks", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--target-fpr", type=float, default=0.01)
    ap.add_argument("--mal-sources", default="", help="pvz. openphish arba urlhaus,openphish (tuščia = visi)")
    ap.add_argument("--max-rows", type=int, default=0, help="greitam išbandymui: atsitiktinė imtis")
    a = ap.parse_args(argv)
    rows, rep = build_dataset(Config().db_path)
    print("duomenys:", rep)
    if a.max_rows and len(rows) > a.max_rows:
        import random; random.Random(a.seed).shuffle(rows); rows = rows[:a.max_rows]
    ms = [s for s in a.mal_sources.split(",") if s] or None
    pw, pooled, meta = run_experiment(rows, a.out, a.train_weeks, a.seed, a.n_estimators, a.target_fpr, mal_sources=ms)
    pd.set_option("display.width", 200)
    print(pooled[["variant", "model", "mode", "thr_mode", "precision", "recall", "f1", "fpr"]].round(4).to_string(index=False))
    ov = pd.read_csv(os.path.join(a.out, "domain_overlap.csv"))
    print("\nkenkėjiškų testo URL dalis, kurių registruotas domenas jau buvo mokyme:")
    print(ov.groupby(["variant", "mode"]).share_mal_domains_seen_in_train.mean().round(3).to_string())
    print("išsaugota:", a.out)

if __name__ == "__main__":
    main()
