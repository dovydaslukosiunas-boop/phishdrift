"""Funkciniai testai R1–R3, R16–R20. Tinklas nenaudojamas: šaltiniai pakeisti netikrais atsakymais.
Tai logikos testai; jie NĖRA eksperimento rezultatai."""
import io, json, re, zipfile
from datetime import datetime, timezone, timedelta
import pytest
from phishdrift.config import Config
from phishdrift import collector as C
from phishdrift.db import connect
from phishdrift.prepare import build_dataset, safe_sample
from phishdrift.urlutil import normalize_url, defang

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)

@pytest.fixture
def cfg(tmp_path):
    return Config(db_path=str(tmp_path / "t.sqlite"), urlhaus_auth_key="dummy", tranco_sample_size=3)

def fake_getter(mapping):
    def g(url, cfg, headers=None):
        for k, v in mapping.items():
            if url.startswith(k):
                if isinstance(v, Exception): raise v
                return v
        raise OSError("nėra: " + url)
    return g

OPEN = b"http://Evil.example.com/login\nhttp://evil.example.com/login\n# komentaras\n\nhttps://bad.example.org:443/a?x=1#frag\n"
URLHAUS = b'# URLhaus\n# id,dateadded,url,url_status,last_online,threat,tags,urlhaus_link,reporter\n"1","2026-11-20 10:00:00","http://malware.example.net/a.exe","online","2026-11-20","malware_download","exe","https://urlhaus.abuse.ch/url/1/","x"\n"2","2026-11-20 10:05:00","http://evil.example.com/login","online","2026-11-20","malware_download","","https://urlhaus.abuse.ch/url/2/","y"\n'

def test_R1_first_seen_and_dedup(cfg):
    fetchers = {"openphish": lambda c: C.fetch_openphish(c, fake_getter({cfg.openphish_url: OPEN}))}
    con = connect(cfg.db_path)
    assert C.run_source(cfg, "openphish", con=con, fetchers=fetchers, now_fn=lambda: T0) == "ok"
    rows = con.execute("SELECT url,first_seen,label FROM urls").fetchall()
    assert len(rows) == 2                                    # dublikatai ir komentarai pašalinti
    assert all(r[1] == "2026-11-20T12:00:00Z" and r[2] == 1 for r in rows)
    # antras ciklas po intervalo: first_seen nesikeičia, last_seen keičiasi
    later = T0 + timedelta(hours=13)
    C.run_source(cfg, "openphish", con=con, fetchers=fetchers, now_fn=lambda: later)
    r = con.execute("SELECT first_seen,last_seen,seen_count FROM urls WHERE url LIKE '%evil%'").fetchone()
    assert r == ("2026-11-20T12:00:00Z", "2026-11-21T01:00:00Z", 2)
    assert con.execute("SELECT COUNT(*) FROM urls").fetchone()[0] == 2

def test_R2_tranco_list_id_and_reproducible_sample(cfg):
    doms = "\n".join(f"{i},site{i}.com" for i in range(1, 51)).encode()
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as zf: zf.writestr("top-1m.csv", doms)
    meta = json.dumps({"list_id": "ABC12", "download": "https://tranco-list.eu/download/ABC12/1000000"}).encode()
    g = fake_getter({cfg.tranco_api: meta, "https://tranco-list.eu/download/": z.getvalue()})
    u1, id1 = C.fetch_tranco(cfg, g, today=T0); u2, id2 = C.fetch_tranco(cfg, g, today=T0)
    assert id1 == id2 == "ABC12" and u1 == u2 and len(u1) == 3   # tas pats ID -> ta pati imtis

def test_R3_dedup_and_class_overlap(cfg):
    con = connect(cfg.db_path)
    now = "2026-11-20T12:00:00Z"
    C.upsert_urls(con, ["http://a.com/x", "http://b.com/"], "openphish", 1, now)
    C.upsert_urls(con, ["http://a.com/x"], "urlhaus", 1, "2026-11-21T00:00:00Z")      # dublikatas tarp šaltinių
    C.upsert_urls(con, ["http://b.com/", "http://c.com/"], "tranco", 0, now)          # persidengia su b.com
    rows, rep = build_dataset(cfg.db_path)
    urls = {r[0]: r for r in rows}
    assert set(urls) == {"http://a.com/x", "http://c.com/"}
    assert urls["http://a.com/x"][2] == now                                            # anksčiausias first_seen
    assert rep["duplicates_removed"] == 1 and rep["class_overlap_removed"] == 2
    labels = {}
    for r in rows: labels.setdefault(r[0], set()).add(r[1])
    assert all(len(v) == 1 for v in labels.values())                                   # 0 URL abiejose klasėse

def test_R16_R19_defang_and_redact():
    s = defang("https://evil.example.com/login?email=a@b.lt&t=1")
    assert s.startswith("hxxps://") and "[.]" in s and "a@b.lt" not in s and "email" not in s
    assert "http" not in safe_sample([("http://x.com/p?q=1", 1, "t", "s")])[0].replace("hxxp", "")

def test_R17_no_secret_in_code():
    import pathlib, phishdrift
    for p in pathlib.Path(phishdrift.__file__).parent.glob("*.py"):
        assert not re.search(r"(?i)auth[-_]?key\s*=\s*[\"'][A-Za-z0-9]{8,}", p.read_text()), p
    with pytest.raises(RuntimeError):
        C.fetch_urlhaus(Config(urlhaus_auth_key=""), fake_getter({}))               # be rakto neveikia

def test_R18_min_interval(cfg):
    fetchers = {"openphish": lambda c: C.fetch_openphish(c, fake_getter({cfg.openphish_url: OPEN}))}
    con = connect(cfg.db_path)
    assert C.run_source(cfg, "openphish", con=con, fetchers=fetchers, now_fn=lambda: T0) == "ok"
    assert C.run_source(cfg, "openphish", con=con, fetchers=fetchers, now_fn=lambda: T0 + timedelta(hours=1)) == "skipped"
    assert C.run_source(cfg, "openphish", con=con, fetchers=fetchers, now_fn=lambda: T0 + timedelta(hours=12, minutes=1)) == "ok"

def test_R20_one_source_down_others_continue(cfg):
    fetchers = {
        "openphish": lambda c: C.fetch_openphish(c, fake_getter({cfg.openphish_url: OSError("nepasiekiama")})),
        "urlhaus": lambda c: C.fetch_urlhaus(c, fake_getter({"https://urlhaus-api.abuse.ch/": URLHAUS})),
        "tranco": lambda c: ([], "X"),
    }
    res = C.run_all(cfg, fetchers=fetchers, now_fn=lambda: T0)
    assert res["openphish"] == "error" and res["urlhaus"] == "ok"
    con = connect(cfg.db_path)
    err = con.execute("SELECT error FROM runs WHERE source='openphish'").fetchone()[0]
    assert "nepasiekiama" in err                                                      # klaida užfiksuota
    assert con.execute("SELECT COUNT(*) FROM urls WHERE source='urlhaus'").fetchone()[0] == 2

def test_normalize():
    assert normalize_url("HTTP://Evil.COM:80/a#f") == "http://evil.com/a"
    assert normalize_url("ftp://x.com") is None and normalize_url("") is None

def test_R17_urlhaus_key_not_logged(cfg):
    cfg2 = Config(db_path=cfg.db_path, urlhaus_auth_key="SECRETKEY123")
    def boom(url, c, headers=None): raise OSError("HTTP Error 410 for " + url)
    with pytest.raises(RuntimeError) as e:
        C.fetch_urlhaus(cfg2, boom)
    assert "SECRETKEY123" not in str(e.value)

def test_urlhaus_csv_parse():
    assert C.parse_urlhaus_csv(URLHAUS.decode()) == ["http://malware.example.net/a.exe", "http://evil.example.com/login"]

def test_urlhaus_dateadded_used_as_event_time(cfg):
    rows = C.parse_urlhaus_rows(URLHAUS.decode())
    assert rows[0] == ("http://malware.example.net/a.exe", "2026-11-20T10:00:00Z")
    con = connect(cfg.db_path)
    C.upsert_urls(con, rows, "urlhaus", 1, "2026-12-01T00:00:00Z")
    ds, rep = build_dataset(cfg.db_path)
    assert {r[2] for r in ds} == {"2026-11-20T10:00:00Z", "2026-11-20T10:05:00Z"}      # ne mūsų first_seen
    assert con.execute("SELECT DISTINCT first_seen FROM urls").fetchall() == [("2026-12-01T00:00:00Z",)]
    assert rep["with_source_timestamp"] == 2

def test_migration_adds_added_at(tmp_path):
    import sqlite3
    p = str(tmp_path / "old.sqlite")
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE urls (id INTEGER PRIMARY KEY, url TEXT NOT NULL, source TEXT NOT NULL, label INTEGER NOT NULL, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL, seen_count INTEGER NOT NULL DEFAULT 1, list_id TEXT, UNIQUE(url, source))")
    c.commit(); c.close()
    con = connect(p)
    assert "added_at" in [r[1] for r in con.execute("PRAGMA table_info(urls)")]
