"""Kennzahlen und Verdikte (reine Funktionen) sowie das Lesen der vorab gerechneten Messreihen."""

from __future__ import annotations

import json
import math

from nnk_constants import MESSUNG
from schach_wert import wert_text, zahl


def lade(name: str):
    return json.loads((MESSUNG / name).read_text(encoding="utf-8"))


def komma(x: float, stellen: int = 1) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def fehlertext(x: float) -> str:
    return komma(x, 4)


def bilanz(paare: list[str]) -> dict:
    """Siege, Remis, Niederlagen und Elo-Unterschied aus Sicht der ersten Einstellung. Jedes Paar sind zwei Partien derselben Eröffnung mit
    getauschten Farben, je in halben Punkten; der Fehlerbereich (95 %) rechnet mit dem Mittel je Paar."""
    ergebnisse = [(int(p[0]), int(p[1])) for p in paare]
    alle = [x for p in ergebnisse for x in p]
    mittel = [(a + b) / 4 for a, b in ergebnisse]
    n = len(mittel)
    m = sum(mittel) / n
    se = math.sqrt(sum((x - m) ** 2 for x in mittel) / (n - 1) / n)

    def elo(s: float) -> float:
        return -400 * math.log10(1 / min(0.999, max(0.001, s)) - 1)

    return {
        "partien": len(alle), "siege": alle.count(2), "remis": alle.count(1), "niederlagen": alle.count(0),
        "elo": elo(m), "von": elo(m - 1.96 * se), "bis": elo(m + 1.96 * se),
    }


# ---------- Verdikte ----------


def verdikt_zug(geaendert: int, figuren_nachher: int, h: int) -> tuple[str, str]:
    """Kernfrage für einen Zug: `geaendert` Figuren auf Feldern, die sich ein- oder ausschalten, gegenüber allen Figuren beim Neurechnen."""
    fort, neu = 2 * h * geaendert, 2 * h * figuren_nachher
    if neu <= fort:
        return "info", (f"Der Zug ändert je Sicht {geaendert} von 768 Eingaben, danach stehen aber nur {figuren_nachher} Figuren auf dem Brett. "
                        f"Fortschreiben kostet {zahl(fort)} Additionen, die erste Schicht neu zu rechnen {zahl(neu)}: Hier spart das "
                        "Fortschreiben nichts.")
    return "success", (f"Der Zug ändert je Sicht nur {geaendert} von 768 Eingaben. Fortschreiben kostet {zahl(fort)} Additionen, die erste "
                       f"Schicht neu zu rechnen {zahl(neu)} ({komma(neu / fort)}-mal so viele). Die Ausgabeschicht wird in beiden Fällen neu "
                       "gerechnet.")


def faktor_suche(z: dict) -> float:
    """Wie viele Male so viele Spalten das Neurechnen addiert wie das Fortschreiben (mit Zurücknehmen)."""
    return z["neu"] / z["fort_gesamt"]


def verdikt_suche(z: dict, h: int) -> tuple[str, str]:
    if not z["bewertungen"]:
        return "info", "In dieser Suche wurde keine Stellung bewertet."
    lohnt = z["neu"] > z["fort_gesamt"]
    text = (f"Über die Suche hinweg wurden {zahl(z['bewertungen'])} Stellungen bewertet. Fortschreiben: {zahl(2 * h * z['fort_gesamt'])} "
            f"Additionen in die erste Schicht, Neurechnen: {zahl(2 * h * z['neu'])}")
    text += (f", also {komma(faktor_suche(z))}-mal so viele." if lohnt else
             ". Hier ist das Neurechnen nicht teurer, also lohnt sich das Fortschreiben mit Zurücknehmen nicht (je weniger "
             "Figuren, desto billiger ist das Neurechnen).")
    if not z["gleich"]:
        return "error", text + " Die beiden Rechnungen liefern verschiedene Ergebnisse; das wäre ein Fehler."
    return ("success" if lohnt else "info"), text + " Zug, Wert und Knotenzahl sind in beiden Fällen dieselben."


def verdikt_netzwert(netz: int, hand: int) -> tuple[str, str]:
    """Netz gegen Handbewertung für eine Stellung (beide aus Sicht der Seite am Zug)."""
    d = netz - hand
    text = f"Netz {wert_text(netz)}, Handbewertung {wert_text(hand)} (Sicht der Seite am Zug, in Bauern)."
    if abs(d) < 50:
        return "info", text + " Die beiden liegen hier weniger als einen halben Bauern auseinander."
    return "info", text + f" Das Netz sieht die Seite am Zug um {komma(abs(d) / 100)} Bauern {'besser' if d > 0 else 'schlechter'}."


def verdikt_partien(stufen: list[dict], duelle: list[dict]) -> tuple[str, str]:
    """Netz gegen Handbewertung. `duelle` in derselben Reihenfolge wie `stufen` (nach Datenmenge aufsteigend)."""
    letzte = bilanz(duelle[-1]["paare"])
    erste = bilanz(duelle[0]["paare"])
    menge = f"{zahl(stufen[-1]['stellungen'])} Stellungen"
    bereich = f"{letzte['von']:+.0f} bis {letzte['bis']:+.0f}"
    anfang = "" if len(duelle) < 2 else (f" Mit {zahl(stufen[0]['stellungen'])} Stellungen waren es {erste['elo']:+.0f} Elo, mit "
                                         f"{menge} {letzte['elo']:+.0f}.")
    if letzte["von"] > 0:
        return "success", (f"Mit {menge} schlägt das Netz die Handbewertung: {letzte['elo']:+.0f} Elo ({bereich}), bei gleicher Knotenzahl "
                           f"je Zug.{anfang}")
    if letzte["bis"] < 0:
        return "warning", (f"Bei dieser Datenmenge reicht es nicht: Mit {menge} verliert das Netz gegen die Handbewertung "
                           f"({letzte['elo']:+.0f} Elo, {bereich}), bei gleicher Knotenzahl je Zug.{anfang}")
    return "info", (f"Mit {menge} lässt sich bei gleicher Knotenzahl je Zug kein Unterschied zur Handbewertung nachweisen: "
                    f"{letzte['elo']:+.0f} Elo, 95-%-Bereich {bereich}.{anfang}")


def rueckgang(stufen: list[dict]) -> float | None:
    """Relative Änderung des Prüffehlers vom vorletzten zum letzten Schritt der Lernkurve."""
    if len(stufen) < 2:
        return None
    return 1 - stufen[-1]["pruef"] / stufen[-2]["pruef"]


def verdikt_lernkurve(stufen: list[dict], hand: dict) -> tuple[str, str]:
    letzte = stufen[-1]
    r = rueckgang(stufen)
    text = (f"Auf neuen Stellungen liegt der Fehler des Netzes mit {zahl(letzte['stellungen'])} Stellungen bei {fehlertext(letzte['pruef'])}, "
            f"der der Handbewertung bei {fehlertext(hand['pruef'])}.")
    if r is not None:
        text += (f" Vom vorletzten zum letzten Schritt ({zahl(stufen[-2]['stellungen'])} → {zahl(letzte['stellungen'])} Stellungen) sank er "
                 f"um {komma(100 * r)} %") if r >= 0 else (f" Vom vorletzten zum letzten Schritt stieg er um {komma(-100 * r)} %")
        text += ": Die Kurve ist noch nicht flach." if r >= 0.02 else ": Hier flacht die Kurve ab."
    return ("success" if letzte["pruef"] < hand["pruef"] else "warning"), text
