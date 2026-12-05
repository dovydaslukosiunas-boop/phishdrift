"""R11–R14, R17, R18, R19, R21 logikos testai su DIRBTINIAIS duomenimis ir netikrais kanalais (be tinklo)."""
import time, socket
import numpy as np
import pytest
from fastapi.testclient import TestClient
from phishdrift import alerts as A
from phishdrift.api import create_app
from phishdrift.train import train_from_rows
from tests.test_evaluate import synth_rows

@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("m") / "model.joblib")
    train_from_rows(synth_rows(weeks=4, per_week=300, n_legit=2000), p, variant="main", model_name="xgb", n_est=30)
    return p

class FakeChannel:
    name = "fake"
    def __init__(self): self.sent = []
    def send(self, text): self.sent.append(text)

class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t

def client(model_path, ch=None, clock=None):
    al = A.Alerter([ch] if ch else [], clock=clock or time.monotonic)
    return TestClient(create_app(model_path, al)), al

# ---------- R11 / R22 ----------
def test_R11_check_returns_class_prob_version(model_path):
    c, _ = client(model_path)
    r = c.post("/check", json={"url": "http://login-secure-1.verify-bank3-1.xyz/a/b?x=1-1"}).json()
    assert r["verdict"] in ("malicious", "benign") and 0 <= r["probability"] <= 1 and r["model"] == "xgb/main" and r["trained_at"]
    assert c.post("/check", json={"url": "https://site5.com/"}).json()["verdict"] == "benign"

def test_R11_20_urls_and_no_network(model_path, monkeypatch):
    c, _ = client(model_path)
    def deny(*a, **k): raise AssertionError("tinklo užklausa!")        # R16: URL neatidaromi
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    urls = [f"https://site{i}.com/" for i in range(20)]
    out = c.post("/check/batch", json={"urls": urls}).json()
    assert len(out) == 20 and all(o["probability"] is not None for o in out)

def test_invalid_and_limits(model_path):
    c, _ = client(model_path)
    assert c.post("/check", json={"url": "ftp://x.com"}).status_code == 422
    assert c.post("/check", json={"url": ""}).status_code == 422
    assert c.post("/check/batch", json={"urls": ["http://a.com"] * 101}).status_code == 422

def test_ip_url_unsupported_by_main_model(model_path):
    c, _ = client(model_path)
    r = c.post("/check", json={"url": "http://1.2.3.4:8080/i"}).json()
    assert r["verdict"] == "unsupported" and r["probability"] is None

def test_no_model_503(tmp_path):
    c = TestClient(create_app(str(tmp_path / "nera.joblib"), A.Alerter([])))
    assert c.get("/health").json()["status"] == "no_model"
    assert c.post("/check", json={"url": "http://a.com"}).status_code == 503

def test_R22_openapi_available(model_path):
    c, _ = client(model_path)
    assert c.get("/openapi.json").json()["paths"].keys() >= {"/check", "/check/batch", "/health"}

# ---------- R13 ----------
def test_R13_threshold_override(model_path, monkeypatch):
    monkeypatch.setenv("PHISHDRIFT_THRESHOLD", "0.999999")
    c, _ = client(model_path)
    r = c.post("/check", json={"url": "http://login-secure-1.verify-bank3-1.xyz/a/b?x=1-1"}).json()
    assert r["threshold"] == 0.999999

# ---------- R12 / R18 ----------
def test_R12_alert_sent_for_malicious(model_path, monkeypatch):
    monkeypatch.setenv("PHISHDRIFT_THRESHOLD", "0.0001")      # priverčiam „kenkėjišką“ verdiktą
    ch = FakeChannel(); c, _ = client(model_path, ch)
    r = c.post("/check", json={"url": "https://site1.com/p?token=SECRET"}).json()
    assert r["verdict"] == "malicious" and r["alert"] == "sent" and len(ch.sent) == 1
    assert "SECRET" not in ch.sent[0] and "hxxp" in ch.sent[0] and "[.]" in ch.sent[0]       # R16, R19
    assert c.post("/check", json={"url": "https://site1.com/p", "alert": False}).json()["alert"] == "none"

def test_R18_rate_limit_one_per_second_and_digest():
    ch, clk = FakeChannel(), Clock()
    al = A.Alerter([ch], min_interval_s=1.1, per_minute_cap=20, clock=clk)
    assert al.notify("http://a1.com/", .9, .5) == "sent"
    clk.t += 0.5
    assert al.notify("http://a2.com/", .9, .5) == "rate_limited"
    assert al.notify("http://a3.com/", .9, .5) == "rate_limited"
    clk.t += 1.0
    assert al.notify("http://a4.com/", .9, .5) == "sent"
    assert "+2" in ch.sent[-1]                       # suminių slopintų perspėjimų pranešimas
    times = []
    for i in range(50):
        clk.t += 0.2
        if al.notify(f"http://h{i}.com/", .9, .5) == "sent": times.append(clk.t)
    assert all(b - a >= 1.1 for a, b in zip(times, times[1:]))        # ne dažniau kaip 1/1,1 s

def test_per_minute_cap_and_host_dedupe():
    ch, clk = FakeChannel(), Clock()
    al = A.Alerter([ch], min_interval_s=0, per_minute_cap=3, host_cooldown_s=3600, clock=clk)
    res = [al.notify(f"http://h{i}.com/", .9, .5) for i in range(5)]
    assert res == ["sent", "sent", "sent", "rate_limited", "rate_limited"]
    clk.t += 61
    assert al.notify("http://h0.com/x", .9, .5) == "deduped"        # tas pats serveris – cooldown
    assert al.notify("http://new.com/", .9, .5) == "sent"

def test_disabled_without_channels():
    assert A.Alerter([]).notify("http://a.com/", .9, .5) == "disabled"

# ---------- R17 ----------
def test_R17_telegram_token_from_env_and_never_logged(monkeypatch):
    env = {"TELEGRAM_BOT_TOKEN": "123:SECRETTOKEN", "TELEGRAM_CHAT_ID": "42"}
    assert [c.name for c in A.channels_from_env(env)] == ["telegram"]
    assert A.channels_from_env({}) == []
    seen = {}
    def opener(req, timeout):
        seen["url"], seen["body"] = req.full_url, req.data
        raise OSError("failed " + req.full_url)
    ch = A.TelegramChannel("123:SECRETTOKEN", "42", opener=opener)
    with pytest.raises(RuntimeError) as e:
        ch.send("x")
    assert "SECRETTOKEN" not in str(e.value) and seen["url"].endswith("/sendMessage")
    import json; assert json.loads(seen["body"])["chat_id"] == "42"

def test_R14_email_fallback():
    class Boom:
        name = "telegram"
        def send(self, t): raise RuntimeError("down")
    class FakeSMTP:
        sent = []
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def starttls(self): pass
        def login(self, u, p): pass
        def send_message(self, m): FakeSMTP.sent.append(m)
    em = A.EmailChannel("smtp.x", 587, "u", "p", "to@x.lt", smtp_factory=FakeSMTP)
    al = A.Alerter([Boom(), em], min_interval_s=0)
    assert al.notify("http://a.com/", .9, .5) == "sent" and len(FakeSMTP.sent) == 1     # atsarginis kanalas

# ---------- R21 ----------
def test_R21_latency_under_1s(model_path):
    c, _ = client(model_path)
    c.post("/check", json={"url": "https://site1.com/"})                 # šildymas
    t = time.perf_counter()
    for i in range(20):
        c.post("/check", json={"url": f"https://site{i}.com/a?b={i}", "alert": False})
    assert (time.perf_counter() - t) / 20 < 1.0

def test_gmail_defaults_only_user_and_app_password():
    ch = A.channels_from_env({"SMTP_USER": "vardas@gmail.com", "SMTP_PASSWORD": "abcd efgh ijkl mnop"})
    assert [c.name for c in ch] == ["email"]
    host, port, user, pw, to, sender = ch[0]._a
    assert (host, port, user, pw, to) == ("smtp.gmail.com", 587, "vardas@gmail.com", "abcdefghijklmnop", "vardas@gmail.com")
    assert A.channels_from_env({"SMTP_USER": "x@kitas.lt", "SMTP_PASSWORD": "p"}) == []     # ne Gmail – reikia SMTP_HOST
    assert A.Alerter(ch).notify.__name__ == "notify"

def test_train_mal_sources_filter(tmp_path):
    rows = synth_rows(weeks=4, per_week=200, n_legit=1500)
    half = [(u, l, t, ("openphish" if (l == 1 and i % 2) else s)) for i, (u, l, t, s) in enumerate(rows)]
    b = train_from_rows(half, str(tmp_path / "op.joblib"), n_est=20, mal_sources=["openphish"])
    assert b["mal_sources"] == ["openphish"]
    full = train_from_rows(half, str(tmp_path / "all.joblib"), n_est=20)
    assert b["n_malicious"] < full["n_malicious"]
    c = TestClient(create_app(str(tmp_path / "op.joblib"), A.Alerter([])))
    assert c.get("/health").json()["model"] == "xgb/main/openphish"
    with pytest.raises(ValueError):
        train_from_rows(half, str(tmp_path / "x.joblib"), n_est=20, mal_sources=["nera_tokio"])
