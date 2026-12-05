"""Duomenų rinkimas (R1, R2, R17, R18, R20).

Kiekvienas šaltinis apdorojamas atskirai: vieno nepasiekiamumas nesustabdo kitų (R20),
kiekvienas bandymas įrašomas į lentelę runs, todėl praleisti ciklai matomi."""
import csv, io, json, logging, random, urllib.request, zipfile
from datetime import datetime, timezone, timedelta

from .config import Config
from .db import connect
from .urlutil import normalize_url

log = logging.getLogger("phishdrift.collector")

# Neprivalomas: naudoti operacinės sistemos sertifikatų saugyklą (Windows pati papildo trūkstamas grandinės dalis).
# Sertifikatų tikrinimas lieka ĮJUNGTAS. Diegimas: pip install truststore
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

def utcnow() -> datetime:
    return datetime.now(timezone.utc)

def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

def http_get(url: str, cfg: Config, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": cfg.user_agent, **(headers or {})})
    with urllib.request.urlopen(req, timeout=cfg.http_timeout_s) as r:  # noqa: S310 (tik https šaltiniai iš konfigūracijos)
        return r.read()

# ---------- parsers (gryni, lengvai testuojami) ----------
def parse_url_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n = normalize_url(line)
        if n:
            out.append(n)
    return out

def parse_urlhaus_rows(text: str) -> list[tuple[str, str | None]]:
    """URLhaus eksporto CSV -> [(url, dateadded ISO UTC)]. '#' eilutės – komentarai; stulpeliai randami pagal antraštę."""
    idx_url, idx_date = 2, 1
    for line in text.splitlines():
        if line.startswith("#") and "url" in line and "," in line:
            cols = [c.strip().strip('"') for c in line.lstrip("# ").split(",")]
            if "url" in cols:
                idx_url = cols.index("url")
                idx_date = cols.index("dateadded") if "dateadded" in cols else -1
    rows = csv.reader(l for l in text.splitlines() if l.strip() and not l.startswith("#"))
    out = []
    for r in rows:
        if len(r) > idx_url:
            n = normalize_url(r[idx_url])
            if n:
                added = None
                if idx_date >= 0 and len(r) > idx_date:
                    try:
                        added = datetime.strptime(r[idx_date].strip(), "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%dT%H:%M:%SZ")
                    except ValueError:
                        added = None
                out.append((n, added))
    return out

def parse_urlhaus_csv(text: str) -> list[str]:
    return [u for u, _ in parse_urlhaus_rows(text)]

def parse_tranco_csv(data: bytes) -> list[str]:
    """Tranco CSV: 'rank,domain'. Priima ir ZIP, ir paprastą CSV."""
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            data = z.read(z.namelist()[0])
    domains = []
    for row in csv.reader(io.StringIO(data.decode("utf-8", "replace"))):
        if len(row) >= 2 and row[1].strip():
            domains.append(row[1].strip().lower())
    return domains

# ---------- DB operacijos ----------
def upsert_urls(con, items, source: str, label: int, now: str, list_id: str | None = None) -> int:
    """items: URL arba (URL, added_at). first_seen = mūsų laikas (R1); added_at – šaltinio data, jei ji yra."""
    best: dict[str, str | None] = {}
    for it in items:
        u, a = (it, None) if isinstance(it, str) else it
        if u not in best or (a and (best[u] is None or a < best[u])):
            best[u] = a
    new = 0
    for u, a in best.items():
        cur = con.execute("UPDATE urls SET last_seen=?, seen_count=seen_count+1, added_at=COALESCE(added_at, ?) WHERE url=? AND source=?",
                          (now, a, u, source))
        if cur.rowcount == 0:
            con.execute("INSERT INTO urls(url,source,label,first_seen,last_seen,list_id,added_at) VALUES (?,?,?,?,?,?,?)",
                        (u, source, label, now, now, list_id, a))
            new += 1
    con.commit()
    return new

def last_success(con, source: str) -> datetime | None:
    row = con.execute("SELECT started_at FROM runs WHERE source=? AND status='ok' ORDER BY id DESC LIMIT 1", (source,)).fetchone()
    return datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) if row else None

def log_run(con, source, started, status, n_fetched=0, n_new=0, list_id=None, error=None):
    con.execute("INSERT INTO runs(source,started_at,status,n_fetched,n_new,list_id,error) VALUES (?,?,?,?,?,?,?)",
                (source, started, status, n_fetched, n_new, list_id, error))
    con.commit()

# ---------- šaltiniai ----------
def fetch_openphish(cfg, getter=http_get) -> tuple[list[str], None]:
    return parse_url_lines(getter(cfg.openphish_url, cfg).decode("utf-8", "replace")), None

def fetch_urlhaus(cfg, getter=http_get) -> tuple[list[str], None]:
    if not cfg.urlhaus_auth_key:
        raise RuntimeError("URLHAUS_AUTH_KEY nenustatytas (nemokamas raktas: auth.abuse.ch)")
    url = cfg.urlhaus_url.replace("{key}", cfg.urlhaus_auth_key)
    try:
        data = getter(url, cfg)
    except Exception as e:  # noqa: BLE001  raktas yra URL dalis – neleidžiame jam patekti į žurnalą ar DB (R17)
        raise RuntimeError(str(e).replace(cfg.urlhaus_auth_key, "***")) from None
    return parse_urlhaus_rows(data.decode("utf-8", "replace")), None

def fetch_tranco(cfg, getter=http_get, today: datetime | None = None) -> tuple[list[str], str]:
    """Grąžina (legitimių domenų imtis kaip URL, sąrašo ID). Imtis atkuriama pagal sąrašo ID (sėkla)."""
    today = today or utcnow()
    list_id = None
    data = None
    for back in (1, 2, 3):  # naujausias sąrašas gali dar nebūti paruoštas
        day = (today - timedelta(days=back)).strftime("%Y-%m-%d")
        try:
            meta = json.loads(getter(cfg.tranco_api + day, cfg))
            list_id = meta.get("list_id")
            dl = meta.get("download")
            if list_id and dl:
                data = getter(dl, cfg)
                break
        except Exception as e:  # noqa: BLE001
            log.warning("Tranco API %s: %s", day, e)
    if data is None:
        data = getter(cfg.tranco_fallback, cfg)
        list_id = list_id or "UNKNOWN"
    domains = parse_tranco_csv(data)
    rnd = random.Random(list_id)
    sample = rnd.sample(domains, min(cfg.tranco_sample_size, len(domains)))
    urls = [u for u in (normalize_url("https://" + d + "/") for d in sample) if u]
    return urls, list_id

SOURCES = {
    "openphish": (fetch_openphish, 1),
    "urlhaus": (fetch_urlhaus, 1),
    "tranco": (fetch_tranco, 0),
}

def run_source(cfg: Config, source: str, con=None, fetchers=None, now_fn=utcnow, force=False) -> str:
    """Vienas rinkimo bandymas. Grąžina statusą: ok | error | skipped."""
    own = con is None
    con = con or connect(cfg.db_path)
    fetchers = fetchers or {k: v[0] for k, v in SOURCES.items()}
    label = SOURCES[source][1]
    now_dt = now_fn()
    started = iso(now_dt)
    try:
        last = last_success(con, source)
        if not force and last and (now_dt - last) < timedelta(hours=cfg.interval(source)):  # R18
            log_run(con, source, started, "skipped")
            return "skipped"
        urls, list_id = fetchers[source](cfg)
        new = upsert_urls(con, urls, source, label, started, list_id)
        log_run(con, source, started, "ok", len(urls), new, list_id)
        log.info("%s: gauta %d, naujų %d", source, len(urls), new)
        return "ok"
    except Exception as e:  # noqa: BLE001  R20: klaida užfiksuojama, kiti šaltiniai tęsiami
        log.error("%s: %s", source, e)
        log_run(con, source, started, "error", error=str(e)[:500])
        return "error"
    finally:
        if own:
            con.close()

def run_all(cfg: Config, **kw) -> dict:
    con = connect(cfg.db_path)
    try:
        return {s: run_source(cfg, s, con=con, **kw) for s in SOURCES}
    finally:
        con.close()
