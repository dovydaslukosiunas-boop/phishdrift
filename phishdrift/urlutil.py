"""URL normalizavimas ir saugus rodymas ataskaitose (R3, R16, R19)."""
from urllib.parse import urlsplit, urlunsplit

DEFAULT_PORTS = {"http": 80, "https": 443}

def normalize_url(url: str) -> str | None:
    """Grąžina normalizuotą URL arba None, jei tai ne http(s) URL.
    Schema ir serveris – mažosiomis, be fragmento, be numatytojo porto; kelias ir užklausa nekeičiami."""
    url = (url or "").strip()
    if not url:
        return None
    if "://" not in url:
        url = "http://" + url
    try:
        p = urlsplit(url)
    except ValueError:
        return None
    scheme = p.scheme.lower()
    if scheme not in DEFAULT_PORTS or not p.hostname:
        return None
    host = p.hostname.lower()
    try:
        port = p.port
    except ValueError:
        return None
    netloc = host if port in (None, DEFAULT_PORTS[scheme]) else f"{host}:{port}"
    if ":" in host:  # IPv6
        netloc = f"[{host}]" + ("" if port in (None, DEFAULT_PORTS[scheme]) else f":{port}")
    path = p.path or "/"
    return urlunsplit((scheme, netloc, path, p.query, ""))

def defang(url: str, redact_query: bool = True) -> str:
    """Saugus URL rodymas ataskaitose: hxxp, [.] ir (pagal nutylėjimą) be užklausos parametrų."""
    p = urlsplit(url)
    query = "?[…]" if (redact_query and p.query) else (("?" + p.query) if p.query else "")
    s = f"{p.scheme}://{p.netloc}{p.path}{query}"
    s = s.replace("http", "hxxp", 1) if s.startswith("http") else s
    return s.replace(".", "[.]")
