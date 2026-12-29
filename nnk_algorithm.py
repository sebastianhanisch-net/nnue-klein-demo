"""Anbindung an den Rechenkern `schachkern` (Rust): Bewertung und Suche mit Netz oder Handbewertung, Zählung der Rechenschritte."""

from __future__ import annotations

from functools import lru_cache

import schachkern

import nnk_constants as C
from nnk_netz import Netz
from schach_brett import lies_fen


@lru_cache(maxsize=None)
def netz(bloecke: int) -> Netz:
    """Das Netz aus `bloecke` Trainingsblöcken (messung/netz_<N>.nn)."""
    return Netz.aus_datei(C.MESSUNG / f"netz_{bloecke}.nn")


def stand(stellung: str, zuege: tuple = ()) -> dict:
    d = schachkern.stand(C.STELLUNGEN[stellung][1], list(zuege))
    d["gespielt"] = list(zuege)
    return d


def bewerte_netz(fen: str, n: Netz) -> int:
    """Netzwert des Rechenkerns ohne Suche, aus Sicht der Seite am Zug."""
    return schachkern.bewerte(fen, "eval=netz", netz=n.daten)


def bewerte_hand(fen: str) -> int:
    return schachkern.bewerte(fen, "eval=full")


def suche(fen: str, tiefe: int, n: Netz, frisch: bool, zuege: tuple = ()) -> dict:
    """Suche der vollen Engine mit Netzbewertung, fortschreibend oder bei jeder Bewertung neu rechnend. `zuege`: die seit `fen` gespielten
    Züge; durchsucht wird die Stellung danach, und für die Wiederholungsregel zählen die gespielten Stellungen mit."""
    return schachkern.suche(fen, C.NETZ_FRISCH if frisch else C.NETZ, tiefe, 0, list(zuege), netz=n.daten)


def zaehlung(fens, tiefe: int, n: Netz, zuege: tuple = ()) -> dict:
    """Zählt über mehrere Stellungen die Netzbewertungen und die in die erste Schicht addierten Spalten, fortschreibend und neu.

    Der Kern zählt beim Fortschreiben die Änderungen beim Ausführen der Züge (und einmal das volle Rechnen der Ausgangsstellung).
    Beim Zurücknehmen zieht er dieselben Spalten wieder ab; `fort_gesamt` zählt das mit. Voraussetzung: Jeder ausgeführte Zug wird
    zurückgenommen (die Suche läuft bis zur festen Tiefe, ohne Knotengrenze). `zuege`: die seit der Stellung gespielten Züge (nur bei einer
    einzelnen Stellung sinnvoll), wie bei `suche`."""
    aus = {"stellungen": 0, "bewertungen": 0, "fort": 0, "fort_gesamt": 0, "neu": 0, "gleich": True}
    for fen in fens:
        a, b = suche(fen, tiefe, n, False, zuege), suche(fen, tiefe, n, True, zuege)
        start = len(lies_fen(schachkern.stand(fen, list(zuege))["fen"]))
        aus["stellungen"] += 1
        aus["bewertungen"] += a["statistik"]["netz_bewertungen"]
        aus["fort"] += a["statistik"]["netz_aenderungen"]
        aus["fort_gesamt"] += 2 * a["statistik"]["netz_aenderungen"] - start
        aus["neu"] += b["statistik"]["netz_aenderungen"]
        aus["gleich"] &= (a["zug"], a["wert"], a["knoten"]) == (b["zug"], b["wert"], b["knoten"])
    return aus
