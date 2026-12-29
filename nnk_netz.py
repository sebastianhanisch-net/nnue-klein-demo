"""Das kleine Netz in reinem Python: Eingaben, Netzdatei lesen und schreiben, erste Schicht rechnen und fortschreiben.

Aufbau (768 → H je Sicht → 1): Je Sicht gibt es 768 Eingaben, eine für jede Kombination aus Figur (6 Arten, eigene oder gegnerische) und
Feld (64). Die erste Schicht summiert für jede Figur auf dem Brett eine Spalte von H Gewichten auf (der **Akkumulator**). Die Ausgabe nimmt
beide Akkumulatoren, zuerst die der Seite am Zug, begrenzt jeden Wert auf 0 bis QA und gewichtet ihn. Alles in ganzen Zahlen, genau wie im
Rechenkern (`kern/src/netz.rs`); diese Datei ist ein zweiter, unabhängiger Rechenweg für die App und die Tests."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from schach_brett import lies_fen, zug_ausfuehren

QA = 255          # Obergrenze der Werte im Akkumulator (entspricht 1,0 im Training)
QB = 64           # Skala der Ausgabegewichte
SKALA = 400       # Ausgabe 1,0 entspricht so vielen Hundertstelbauern
GRENZE = 28_000   # Netzwerte werden auf ±28.000 begrenzt
EINGABEN = 768    # je Sicht
ARTEN = "pnbrqk"
ART_NAMEN = {"p": "Bauer", "n": "Springer", "b": "Läufer", "r": "Turm", "q": "Dame", "k": "König"}
BUCHSTABEN_DE = {"p": "B", "n": "S", "b": "L", "r": "T", "q": "D", "k": "K"}


def feldnummer(feld: str) -> int:
    """a1 = 0, b1 = 1, …, h8 = 63."""
    return (int(feld[1]) - 1) * 8 + "abcdefgh".index(feld[0])


def merkmal(figur: str, feld: str, sicht: int) -> int:
    """Nummer der Eingabe (0 bis 767) einer Figur (FEN-Buchstabe) auf einem Feld aus Sicht 0 (Weiß) oder 1 (Schwarz).

    Erst die sechs Arten der eigenen, dann die der fremden Figuren, je 64 Felder. Aus Sicht von Schwarz wird das Brett gespiegelt
    (a1 ↔ a8), damit beide Seiten „von unten“ schauen."""
    art = ARTEN.index(figur.lower())
    farbe = 0 if figur.isupper() else 1
    s64 = feldnummer(feld)
    return ((1 if farbe != sicht else 0) * 6 + art) * 64 + (s64 ^ 56 if sicht else s64)


def eingaben(fen: str, sicht: int) -> list[int]:
    """Die eingeschalteten Eingaben (eine je Figur) einer Stellung aus einer Sicht, aufsteigend."""
    return sorted(merkmal(f, feld, sicht) for feld, f in lies_fen(fen).items())


def eingabe_name(nummer: int, sicht: int) -> str:
    """Zum Beispiel „eigener Springer f3“: aus Sicht der Seite `sicht`, Feld im echten Brett."""
    gruppe, s64 = divmod(nummer, 64)
    art = ARTEN[gruppe % 6]
    if sicht:
        s64 ^= 56
    feld = "abcdefgh"[s64 % 8] + str(s64 // 8 + 1)
    genus = {"p": "er", "n": "er", "b": "er", "r": "er", "q": "e", "k": "er"}[art]
    wessen = ("eigen" if gruppe < 6 else "fremd") + genus
    return f"{wessen} {ART_NAMEN[art]} {feld}"


@dataclass(frozen=True)
class Aenderung:
    """Eine Figur, die ein Zug von einem Feld nimmt (vorzeichen -1) oder auf ein Feld stellt (+1)."""

    figur: str
    feld: str
    vorzeichen: int


def aenderungen(fen: str, zug: str) -> list[Aenderung]:
    """Welche Figuren sich durch den Zug vom Brett verschieben: erst das Abziehen, dann das Hinzufügen (auch Rochade, en passant,
    Umwandlung). Jede Änderung gilt für beide Sichten."""
    vorher = lies_fen(fen)
    nachher = zug_ausfuehren(vorher, zug)
    weg = [Aenderung(f, feld, -1) for feld, f in vorher.items() if nachher.get(feld) != f]
    dazu = [Aenderung(f, feld, 1) for feld, f in nachher.items() if vorher.get(feld) != f]
    return sorted(weg, key=lambda a: a.feld) + sorted(dazu, key=lambda a: a.feld)


@dataclass(frozen=True)
class Netz:
    h: int
    w: tuple      # 768·H Gewichte: w[i·H + j] für Eingabe i, Neuron j
    b: tuple      # H Achsenabschnitte
    out: tuple    # 2H Ausgabegewichte: erst Seite am Zug, dann Gegner
    ob: int       # Achsenabschnitt der Ausgabe
    daten: bytes  # die Datei selbst, so wie sie der Rechenkern bekommt

    @classmethod
    def lesen(cls, daten: bytes) -> Netz:
        if len(daten) < 8 or daten[:4] != b"NN01":
            raise ValueError("keine Netzdatei")
        h = struct.unpack_from("<I", daten, 4)[0]
        if not 1 <= h <= 1024:
            raise ValueError("Netzbreite außerhalb 1 bis 1024")
        n = EINGABEN * h + h + 2 * h
        if len(daten) != 8 + 2 * n + 4:
            raise ValueError("Netzdatei hat die falsche Länge")
        werte = struct.unpack_from(f"<{n}h", daten, 8)
        ob = struct.unpack_from("<i", daten, 8 + 2 * n)[0]
        return cls(h, werte[: EINGABEN * h], werte[EINGABEN * h: EINGABEN * h + h], werte[EINGABEN * h + h:], ob, daten)

    @classmethod
    def aus_datei(cls, pfad: Path) -> Netz:
        return cls.lesen(Path(pfad).read_bytes())

    def spalte(self, nummer: int) -> tuple:
        """Die H Gewichte einer Eingabe: genau das wird beim Ein- oder Ausschalten addiert bzw. abgezogen."""
        return self.w[nummer * self.h: (nummer + 1) * self.h]

    def akkumulator(self, fen: str) -> list[list[int]]:
        """Erste Schicht neu gerechnet: [Sicht Weiß, Sicht Schwarz], je H Werte."""
        acc = [list(self.b), list(self.b)]
        for feld, figur in lies_fen(fen).items():
            for sicht in (0, 1):
                for j, w in enumerate(self.spalte(merkmal(figur, feld, sicht))):
                    acc[sicht][j] += w
        return acc

    def fortschreiben(self, acc: list[list[int]], fen: str, zug: str) -> list[list[int]]:
        """Erste Schicht nach dem Zug aus der vorherigen: nur die geänderten Spalten addieren bzw. abziehen."""
        neu = [list(acc[0]), list(acc[1])]
        for a in aenderungen(fen, zug):
            for sicht in (0, 1):
                for j, w in enumerate(self.spalte(merkmal(a.figur, a.feld, sicht))):
                    neu[sicht][j] += a.vorzeichen * w
        return neu

    def ausgabe(self, acc: list[list[int]], seite: int) -> int:
        """Wert in Hundertstelbauern aus Sicht der Seite am Zug (0 Weiß, 1 Schwarz)."""
        summe = self.ob
        for k, sicht in enumerate((seite, seite ^ 1)):
            for a, w in zip(acc[sicht], self.out[k * self.h: (k + 1) * self.h]):
                summe += min(max(a, 0), QA) * w
        zaehler, nenner = summe * SKALA, QA * QB
        wert = zaehler // nenner if zaehler >= 0 else -(-zaehler // nenner)  # zur Null hin abgeschnitten wie in Rust
        return max(-GRENZE, min(GRENZE, wert))

    def wert(self, fen: str) -> int:
        return self.ausgabe(self.akkumulator(fen), 0 if fen.split()[1] == "w" else 1)


def schreiben(h: int, w, b, out, ob: int) -> bytes:
    """Netzdatei im Format des Rechenkerns ("NN01", H, i16-Werte, i32 Achsenabschnitt)."""
    werte = [*w, *b, *out]
    if len(werte) != EINGABEN * h + 3 * h:
        raise ValueError("falsche Zahl von Gewichten")
    return b"NN01" + struct.pack("<I", h) + struct.pack(f"<{len(werte)}h", *werte) + struct.pack("<i", ob)


def operationen(figuren_geaendert: int, h: int) -> int:
    """Additionen von Gewichten in die erste Schicht: je geänderter Figur eine Spalte von H Werten in jeder der zwei Sichten."""
    return 2 * h * figuren_geaendert
