"""Konfigūracija. Paslaptys – tik iš aplinkos kintamųjų (R17), niekada ne iš kodo."""
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    db_path: str = os.environ.get("PHISHDRIFT_DB", "phishdrift.sqlite")
    # Šaltinių adresai – PATIKRINTI oficialiuose puslapiuose prieš naudojant (adresai gali keistis).
    openphish_url: str = os.environ.get("OPENPHISH_URL", "https://openphish.com/feed.txt")
    # Oficialus eksportas (urlhaus.abuse.ch/api): raktas įrašomas į patį adresą. Neleisti dažniau nei kas 5 min.
    urlhaus_url: str = os.environ.get("URLHAUS_URL", "https://urlhaus-api.abuse.ch/v2/files/exports/{key}/recent.csv")
    tranco_api: str = os.environ.get("TRANCO_API", "https://tranco-list.eu/api/lists/date/")
    tranco_fallback: str = os.environ.get("TRANCO_FALLBACK", "https://tranco-list.eu/top-1m.csv.zip")
    # R17: raktas tik iš aplinkos
    urlhaus_auth_key: str = os.environ.get("URLHAUS_AUTH_KEY", "")
    # R18: minimalūs intervalai tarp sėkmingų atsisiuntimų (valandomis)
    min_interval_h: dict = None
    tranco_sample_size: int = int(os.environ.get("TRANCO_SAMPLE", "2000"))
    http_timeout_s: int = 60
    user_agent: str = "phishdrift-coursework/0.1 (academic research)"

    def interval(self, source: str) -> float:
        d = self.min_interval_h or {"openphish": 12.0, "urlhaus": 1.0, "tranco": 24.0}
        return d[source]
