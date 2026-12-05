"""Duomenų paruošimas (R3, R16, R19): dublikatai, klasių persidengimas, saugus rodymas."""
from .db import connect
from .urlutil import defang
from urllib.parse import urlsplit

def build_dataset(db_path: str):
    """Grąžina (eilutės, ataskaita). Eilutė: (url, label, laikas, source); laikas = šaltinio pridėjimo data (jei yra), kitaip mūsų first_seen.
    Vienas URL = viena eilutė (anksčiausias first_seen). URL, esantys abiejose klasėse, pašalinami."""
    con = connect(db_path)
    try:
        rows = con.execute("SELECT url,label,COALESCE(added_at,first_seen),source,added_at FROM urls ORDER BY 3").fetchall()
    finally:
        con.close()
    by_url: dict[str, list] = {}
    for r in rows:
        by_url.setdefault(r[0], []).append(r)
    kept, dup_removed, overlap_removed = [], 0, 0
    for url, rs in by_url.items():
        labels = {r[1] for r in rs}
        if len(labels) > 1:
            overlap_removed += len(rs)
            continue
        dup_removed += len(rs) - 1
        kept.append(min(rs, key=lambda r: r[2])[:4])  # anksčiausias laikas
    kept.sort(key=lambda r: r[2])
    report = {"total_rows": len(rows), "duplicates_removed": dup_removed,
              "class_overlap_removed": overlap_removed, "kept": len(kept),
              "malicious": sum(1 for r in kept if r[1] == 1), "legit": sum(1 for r in kept if r[1] == 0),
              "with_source_timestamp": sum(1 for r in rows if r[4])}
    return kept, report

def host_overlap(rows) -> int:
    """Kontrolė: kiek legitimių serverių pavadinimų sutampa su kenkėjiškų URL serveriais (informacinė)."""
    mal = {urlsplit(r[0]).hostname for r in rows if r[1] == 1}
    return sum(1 for r in rows if r[1] == 0 and urlsplit(r[0]).hostname in mal)

def safe_sample(rows, n=5):
    """Pavyzdžiai ataskaitai: defanginti, be užklausos parametrų."""
    return [defang(r[0]) for r in rows[:n]]
