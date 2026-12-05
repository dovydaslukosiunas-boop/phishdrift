"""Komandinė eilutė:  python -m phishdrift.cli collect | status | report"""
import argparse, logging, sys
from .config import Config
from .collector import run_all, run_source, SOURCES
from .db import connect
from .prepare import build_dataset, host_overlap, safe_sample

def main(argv=None):
    ap = argparse.ArgumentParser(prog="phishdrift")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="vienas rinkimo ciklas (paleisti pagal tvarkaraštį)")
    c.add_argument("--source", choices=list(SOURCES))
    c.add_argument("--force", action="store_true", help="ignoruoti minimalų intervalą (naudoti atsargiai, R18)")
    sub.add_parser("status", help="rinkimo bandymai ir įrašų skaičiai")
    sub.add_parser("report", help="paruošimo ataskaita (R3)")
    t = sub.add_parser("train", help="apmokyti ir išsaugoti galutinį modelį API paslaugai")
    t.add_argument("--variant", choices=["main", "host", "all"], default="main")
    t.add_argument("--model", choices=["xgb", "rf"], default="xgb")
    t.add_argument("--out", default="models/model.joblib")
    t.add_argument("--mal-sources", default="", help="kenkėjiškos klasės šaltiniai, pvz. openphish (tuščia = visi)")
    sv = sub.add_parser("serve", help="paleisti FastAPI paslaugą (http://127.0.0.1:8000/docs)")
    sv.add_argument("--host", default="127.0.0.1"); sv.add_argument("--port", type=int, default=8000)
    sub.add_parser("alerts-test", help="išsiųsti bandomąjį perspėjimą sukonfigūruotais kanalais (R12)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config()
    if a.cmd == "collect":
        res = {a.source: run_source(cfg, a.source, force=a.force)} if a.source else run_all(cfg, force=a.force)
        print(res)
        return 0 if "error" not in res.values() else 1
    if a.cmd == "train":
        from .train import train_from_rows
        rows, rep = build_dataset(cfg.db_path)
        b = train_from_rows(rows, a.out, a.variant, a.model, mal_sources=[x for x in a.mal_sources.split(",") if x] or None)
        print({k: v for k, v in b.items() if k != "model"}); return 0
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("phishdrift.api:get_app", factory=True, host=a.host, port=a.port); return 0
    if a.cmd == "alerts-test":
        from .alerts import Alerter, channels_from_env
        ch = channels_from_env()
        if not ch:
            print("Nėra sukonfigūruotų kanalų (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID arba SMTP_*)"); return 1
        print(Alerter(ch).notify("http://test.example.com/login?x=1", 0.99, 0.5)); return 0
    con = connect(cfg.db_path)
    if a.cmd == "status":
        for r in con.execute("SELECT source,status,COUNT(*),MAX(started_at) FROM runs GROUP BY source,status"):
            print("run", r)
        for r in con.execute("SELECT source,label,COUNT(*),MIN(first_seen),MAX(first_seen) FROM urls GROUP BY source,label"):
            print("urls", r)
    elif a.cmd == "report":
        rows, rep = build_dataset(cfg.db_path)
        print(rep); print("serverių sutapimas (info):", host_overlap(rows)); print("pavyzdžiai:", safe_sample(rows))
    return 0

if __name__ == "__main__":
    sys.exit(main())
