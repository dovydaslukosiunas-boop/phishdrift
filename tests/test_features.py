"""Funkciniai R4 testai. Tai logikos testai, ne eksperimento rezultatai."""
import socket
import pytest
from phishdrift import features as F

URLS = (["http://115.50.217.75:47190/i", "https://example.com/", "http://login-secure.paypal-verify.example.net/a/b/c.php?x=1&y=2",
         "https://xn--e1afmkfd.xn--p1ai/", "http://[2001:db8::1]:8080/x", "https://a.co/%41%42?q=%20", "http://x.y/"] +
        [f"https://site{i}.example.org/p{i}?a={i}" for i in range(93)])

def test_R4_fixed_length_no_network(monkeypatch):
    def deny(*a, **k): raise AssertionError("tinklo užklausa!")
    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    for fs in ("full", "host_only", "domain_only"):
        n = len(F.feature_names(fs))
        vecs = [F.extract(u, fs) for u in URLS]
        assert len(URLS) == 100 and all(len(v) == n for v in vecs)

def test_deterministic_and_finite():
    import math
    a = [F.extract(u) for u in URLS]; b = [F.extract(u) for u in URLS]
    assert a == b and all(math.isfinite(x) for v in a for x in v)

def test_values():
    d = dict(zip(F.feature_names(), F.extract("http://115.50.217.75:47190/i")))
    assert d["host_is_ip"] == 1 and d["has_port"] == 1 and d["is_https"] == 0
    d = dict(zip(F.feature_names(), F.extract("http://login-secure.paypal-verify.example.net/a/b/c.php?x=1&y=2")))
    assert d["host_keywords"] >= 3 and d["path_depth"] == 3 and d["query_params"] == 2 and d["path_has_ext"] == 1

def test_host_only_ignores_path():
    assert F.extract("https://example.com/", "host_only") == F.extract("https://example.com/very/long/path?x=1", "host_only")

def test_bad_feature_set():
    with pytest.raises(ValueError): F.extract("http://a.b/", "x")

def test_domain_only_ignores_subdomain_www_and_path():
    a = F.extract("https://google.com/", "domain_only")
    assert a == F.extract("https://www.google.com/", "domain_only") == F.extract("http://mail.google.com/a/b?x=1", "domain_only")
    assert F.extract("https://login.example.co.uk/", "domain_only") == F.extract("https://example.co.uk/", "domain_only")   # co.uk – sufiksas
    assert F.registered_domain("www.google.com") == "google.com" and F.registered_domain("a.b.example.co.uk") == "example.co.uk"

def test_domain_only_different_domains_differ():
    assert F.extract("https://google.com/", "domain_only") != F.extract("https://verify-bank-login-123.top/", "domain_only")
