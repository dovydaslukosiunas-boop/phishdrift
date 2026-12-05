"""Leksiniai URL požymiai (R4). Tik iš URL teksto, jokių tinklo užklausų (DNS, WHOIS, HTTP) – R16.

Trys rinkiniai:
  "full"        – visas URL (serveris + kelias + užklausa)
  "host_only"   – tik serverio pavadinimas (įskaitant subdomenus)
  "domain_only" – tik registruotas domenas (eTLD+1, pvz. 'google.com' iš 'www.google.com'). Legitimūs Tranco įrašai yra
                  registruoti domenai be 'www.', o kelias ir subdomenai pas kenkėjiškus URL dažni – tokie požymiai
                  atskleistų šaltinį, o ne sukčiavimą (Arp et al., 2022). Todėl pagrindinis variantas naudoja tik domeną.
"""
import ipaddress, math, re
from functools import lru_cache
from collections import Counter
from urllib.parse import urlsplit, unquote

KEYWORDS = ("login", "signin", "secure", "account", "verify", "update", "bank", "confirm", "password", "wallet", "paypal")
SPECIAL = "@%=&?~#"

def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())

def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False

_EXT = None

@lru_cache(maxsize=500_000)
def split_domain(host: str):
    """(registruotas domenas, antrinio lygio domenas, sufiksas). Naudoja tldextract įtaisytą viešų sufiksų sąrašą (be tinklo)."""
    global _EXT
    if _EXT is None:
        import tldextract
        _EXT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
    r = _EXT(host)
    if r.domain and r.suffix:
        return f"{r.domain}.{r.suffix}", r.domain, r.suffix
    return host, host, ""

def registered_domain(host: str) -> str:
    return split_domain(host)[0]

def _domain_features(host: str) -> dict:
    is_ip = _is_ip(host)
    dom, sld, suffix = (host, host, "") if is_ip else split_domain(host)
    return {
        "dom_len": len(dom),
        "dom_sld_len": len(sld),
        "dom_hyphens": dom.count("-"),
        "dom_digits": sum(c.isdigit() for c in dom),
        "dom_digit_ratio": (sum(c.isdigit() for c in dom) / len(dom)) if dom else 0.0,
        "dom_entropy": _entropy(dom),
        "dom_suffix_len": len(suffix),
        "dom_suffix_parts": suffix.count(".") + 1 if suffix else 0,
        "dom_keywords": sum(k in dom for k in KEYWORDS),
        "dom_has_xn": int("xn--" in dom),
        "dom_is_ip": int(is_ip),
    }

def _host_features(host: str) -> dict:
    labels = host.split(".") if host else [""]
    is_ip = _is_ip(host)
    return {
        "host_len": len(host),
        "host_dots": host.count("."),
        "host_hyphens": host.count("-"),
        "host_digits": sum(c.isdigit() for c in host),
        "host_digit_ratio": (sum(c.isdigit() for c in host) / len(host)) if host else 0.0,
        "host_entropy": _entropy(host),
        "host_labels": len(labels),
        "host_longest_label": max(len(l) for l in labels),
        "host_tld_len": 0 if is_ip else len(labels[-1]),
        "host_keywords": sum(k in host for k in KEYWORDS),
        "host_is_ip": int(is_ip),
        "host_has_xn": int("xn--" in host),
    }

def _rest_features(url: str, p) -> dict:
    path, query = unquote(p.path), p.query
    try:
        has_port = int(p.port is not None)
    except ValueError:
        has_port = 0
    return {
        "url_len": len(url),
        "path_len": len(path),
        "path_depth": len([seg for seg in path.split("/") if seg]),
        "query_len": len(query),
        "query_params": query.count("&") + 1 if query else 0,
        "url_digits": sum(c.isdigit() for c in url),
        "url_special": sum(url.count(c) for c in SPECIAL),
        "url_entropy": _entropy(url),
        "has_at": int("@" in p.netloc),
        "has_port": has_port,
        "is_https": int(p.scheme == "https"),
        "pct_encoded": url.count("%"),
        "path_keywords": sum(k in (path + query).lower() for k in KEYWORDS),
        "path_has_ext": int(bool(re.search(r"\.[a-z0-9]{1,5}$", path.lower()))),
    }

_HOST_NAMES = list(_host_features("a.b").keys())
_REST_NAMES = list(_rest_features("http://a.b/", urlsplit("http://a.b/")).keys())

_DOM_NAMES = list(_domain_features("a.com").keys())

def feature_names(feature_set: str = "full") -> list[str]:
    if feature_set == "domain_only":
        return list(_DOM_NAMES)
    if feature_set == "host_only":
        return list(_HOST_NAMES)
    if feature_set == "full":
        return _HOST_NAMES + _REST_NAMES
    raise ValueError(feature_set)

def extract(url: str, feature_set: str = "full") -> list[float]:
    p = urlsplit(url)
    host = (p.hostname or "").lower()
    if feature_set == "domain_only":
        d = _domain_features(host)
        return [float(d[n]) for n in _DOM_NAMES]
    d = _host_features(host)
    if feature_set == "full":
        d.update(_rest_features(url, p))
    elif feature_set != "host_only":
        raise ValueError(feature_set)
    return [float(d[n]) for n in feature_names(feature_set)]

def has_ip_host(url: str) -> bool:
    return _is_ip((urlsplit(url).hostname or "").lower())
