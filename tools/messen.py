"""Rechnet die Messreihen der Demo vorab und schreibt sie nach messung/. Vorher `python tools/lernen.py` (Netze und Lernkurve).

    python tools/messen.py            # Rechenschritte und Partien (die Partien dauern einige Minuten je Netz)
    python tools/messen.py schnell    # nur die Rechenschritte

1. rechenschritte.json: Netzbewertungen und addierte Spalten über die zwölf festen Stellungen, Tiefe 1 bis 4, fortschreibend und neu.
2. partien.json: je Netz der Lernkurve gegen die volle Handbewertung bei gleicher Suche, 8.000 Knoten je Zug, 200 Eröffnungen mit
   getauschten Farben; gespeichert wird je Eröffnung das Ergebnis beider Partien in halben Punkten aus Sicht des Netzes, dazu eine
   Prüfsumme der Netzdatei. Partien eines unveränderten Netzes werden nicht neu gespielt (sie sind bei fester Knotenzahl gleich).
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import schachkern  # noqa: E402

import nnk_algorithm as A  # noqa: E402
import nnk_constants as C  # noqa: E402
import nnk_evaluation as E  # noqa: E402

ERGEBNIS = ROOT / "messung"
THREADS = 4


def zugfolgen() -> list[list[str]]:
    zeilen = (ERGEBNIS / "eroeffnungen_200.txt").read_text(encoding="utf-8").split("\n")
    return [z.split() for z in zeilen if z]


def rechenschritte() -> list[dict]:
    netz = A.netz(C.NETZ_GROSS)
    return [{"tiefe": t, "h": netz.h, **A.zaehlung(C.ZWOELF, t, netz)} for t in range(C.TIEFE_MIN, C.ZAEHL_TIEFE + 1)]


def partien(bloecke: int, eroeffnungen: list[list[str]], threads: int = THREADS) -> list[str]:
    """Netz (aus `bloecke` Blöcken) gegen die Handbewertung, Punkte aus Sicht des Netzes."""
    paare = schachkern.duell(C.NETZ, C.HAND, eroeffnungen, C.PARTIE_KNOTEN, threads, netz_a=A.netz(bloecke).daten)
    return [f"{x}{y}" for x, y in paare]


def pruefsumme(bloecke: int) -> str:
    return hashlib.sha256(A.netz(bloecke).daten).hexdigest()


def schreibe(name: str, daten) -> None:
    (ERGEBNIS / name).write_text(json.dumps(daten, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(name, "geschrieben", flush=True)


if __name__ == "__main__":
    schreibe("rechenschritte.json", rechenschritte())
    if "schnell" not in sys.argv:
        pfad = ERGEBNIS / "partien.json"
        alt = {d["netz_sha"]: d for d in E.lade("partien.json")} if pfad.exists() else {}
        ergebnisse = []
        for n in C.NETZE:
            kopf = {"bloecke": n, "netz_sha": pruefsumme(n), "a": C.NETZ, "b": C.HAND, "knoten": C.PARTIE_KNOTEN}
            vorher = alt.get(kopf["netz_sha"])
            paare = vorher["paare"] if vorher and all(vorher[k] == kopf[k] for k in ("a", "b", "knoten")) else partien(n, zugfolgen())
            ergebnisse.append({**kopf, "paare": paare})
            b = E.bilanz(ergebnisse[-1]["paare"])
            print(f"{n} Blöcke: {b['siege']}/{b['remis']}/{b['niederlagen']}, {b['elo']:+.0f} ({b['von']:+.0f} bis {b['bis']:+.0f})", flush=True)
            schreibe("partien.json", ergebnisse)
