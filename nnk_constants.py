"""Stellungen, Regler-Grenzen, Presets und Partie-Einstellungen der Demo „Kleines Netz“."""

import json
from pathlib import Path

MESSUNG = Path(__file__).resolve().parent / "messung"

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Schlüssel -> (Anzeigename, FEN, voreingestellter Zug)
STELLUNGEN = {
    "start": ("Startstellung", START, "g1f3"),
    "schlag": ("Läufer schlägt Springer", "r2qkb1r/ppp2ppp/2n2n2/3pp1B1/2B1P1b1/3P1N2/PPP2PPP/RN1QK2R w KQkq - 0 1", "g5f6"),
    "rochade": ("Rochade (volles Mittelspiel)", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "e1g1"),
    "umwandlung": ("Bauer schlägt und wird Dame", "r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8q"),
    "enpassant": ("Schlagen im Vorbeigehen", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6"),
    "ohne_dame": ("Schwarz ohne Dame", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4"),
    "endspiel": ("Turmendspiel mit Bauern", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "b4f4"),
}

# Zwölf feste Stellungen für die Zählung der Rechenschritte (wie in den anderen Demos der Reihe).
ZWOELF = (
    START,
    STELLUNGEN["rochade"][1],
    STELLUNGEN["endspiel"][1],
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnb1kbn1/pp1ppppr/1q6/7p/2pNP2P/5P2/PPPP2P1/RNBQKB1R w KQq - 3 1",
    "rnbqkbnr/1pppp3/p4p2/5Ppp/2P5/1P6/P2PP1PP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbn1/ppp1p1pr/3p1p2/1P5p/8/P1P2N2/3PPPPP/RNBQKB1R w KQq - 0 1",
    "rn1qkbnr/pb1pppp1/2p4p/7Q/1pP1P2P/N7/PP1P1PP1/R1B1KBNR w KQkq - 2 1",
    "1rbqkbnr/ppp3pp/2n5/3ppp2/7P/1P4P1/P1PPPP1R/RNBQKBN1 w Qk - 1 1",
    "rnb1kbnr/pppp1pp1/4p2p/8/1P1q4/P2P2PN/2P1PP1P/RNBQKB1R w KQkq - 1 1",
    "r1b1kb1r/pppp1pp1/2n4n/4p1qp/1P3N2/2P3P1/P2PPP1P/RNBQKB1R w KQkq - 1 1",
    "rnbqkbnr/1p3pp1/p1ppp2p/7P/6P1/1PP5/P2PPP2/RNBQKBNR w KQkq - 0 1",
)

# Die Netze der Lernkurve: Zahl der Trainingsblöcke (je 5.000 Partien), aus der Messdatei gelesen.
LERNKURVE = json.loads((MESSUNG / "lernkurve.json").read_text(encoding="utf-8"))
NETZE = tuple(z["bloecke"] for z in LERNKURVE["stufen"])
NETZ_GROSS = NETZE[-1]

TIEFE_MIN, TIEFE_MAX, TIEFE_STANDARD = 1, 4, 3
ZAEHL_TIEFE = 4                      # Tiefe der Zählung über die zwölf Stellungen

SUCHE = "qs,order,tt,pvs,asp,nmp,lmr,chk,prune,see,ttbits=16"     # alle Techniken der Reihe
NETZ = SUCHE + ",eval=netz"
NETZ_FRISCH = NETZ + ",netz_frisch"
HAND = SUCHE + ",eval=full"

PARTIE_KNOTEN = 8000

PRESETS = {
    "Ein stiller Zug (Voreinstellung)": {"stellung": "start", "netz": NETZ_GROSS, "tiefe": TIEFE_STANDARD},
    "Schlagzug: drei Eingaben": {"stellung": "schlag", "netz": NETZ_GROSS, "tiefe": TIEFE_STANDARD},
    "Rochade: vier Eingaben": {"stellung": "rochade", "netz": NETZ_GROSS, "tiefe": TIEFE_STANDARD},
    "Schwarz ohne Dame": {"stellung": "ohne_dame", "netz": NETZ_GROSS, "tiefe": TIEFE_STANDARD},
    "Dasselbe mit wenig Partien": {"stellung": "ohne_dame", "netz": NETZE[0], "tiefe": TIEFE_STANDARD},
}
PRESET_HELP = {
    "Ein stiller Zug (Voreinstellung)": "Sg1–f3: eine Eingabe geht aus, eine an.",
    "Schlagzug: drei Eingaben": "Der Läufer schlägt den Springer: zwei Eingaben gehen aus, eine an.",
    "Rochade: vier Eingaben": "König und Turm ziehen zugleich.",
    "Schwarz ohne Dame": "Was sagt das Netz, was die Handbewertung, wenn Schwarz die Dame fehlt?",
    "Dasselbe mit wenig Partien": "Das Netz aus der kleinsten Datenmenge bewertet dieselbe Stellung.",
}
