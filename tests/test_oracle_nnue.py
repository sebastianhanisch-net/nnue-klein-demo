"""Orakel: das Netz im Rechenkern gegen zwei eigene Rechnungen in ganzen Zahlen (NumPy/SciPy aus tools/lernen.py und reines Python aus
nnk_netz.py) und das Fortschreiben gegen das Neurechnen."""

import random

import numpy as np
import pytest
import schachkern

import nnk_algorithm as A
import nnk_constants as C
import nnk_netz as N
import schach_ref as R
from schach_brett import lies_fen
from tools import lernen as L

FENS = [fen for _, fen, _ in C.STELLUNGEN.values()] + list(C.ZWOELF)


def zufallsstellungen(anzahl, seed):
    """Stellungen nach zufälligen Zügen aus den Teststellungen (Python-Zufall mit festem Zufalls-Seed, nur für die Tests)."""
    zufall = random.Random(seed)
    out = []
    while len(out) < anzahl:
        fen = zufall.choice(FENS)
        for _ in range(zufall.randint(1, 40)):
            stand = schachkern.stand(fen)
            if not stand["legal"] or stand["ende"]:
                break
            fen = schachkern.stand(fen, [zufall.choice(stand["legal"])])["fen"]
        out.append(fen)
    return out


def zufallsnetz(h, seed, spanne_w, spanne_o):
    """Netz mit zufälligen ganzen Zahlen, um Begrenzung, Vorzeichen und Abschneiden auszureizen."""
    zufall = np.random.default_rng(seed)
    w = zufall.integers(-spanne_w, spanne_w + 1, 768 * h)
    return N.Netz.lesen(N.schreiben(h, w.tolist(), zufall.integers(-300, 301, h).tolist(), zufall.integers(-spanne_o, spanne_o + 1, 2 * h).tolist(),
                                    int(zufall.integers(-2_000_000, 2_000_000))))


NETZE = [A.netz(n) for n in C.NETZE] + [zufallsnetz(8, 1, 200, 200), zufallsnetz(3, 2, 30000, 30000)]


def saetze_aus_fen(fens):
    saetze = np.zeros(len(fens), L.SATZ)
    for i, fen in enumerate(fens):
        for feld, figur in lies_fen(fen).items():
            art = "pnbrqk".index(figur.lower()) + 1
            saetze[i]["brett"][N.feldnummer(feld)] = art + (8 if figur.islower() else 0)
        saetze[i]["seite"] = fen.split()[1] == "b"
    return saetze


@pytest.mark.parametrize("nummer", range(len(NETZE)))
def test_kern_gleich_numpy_gleich_python(nummer):
    netz = NETZE[nummer]
    fens = FENS + zufallsstellungen(150, nummer + 1)
    kern = [A.bewerte_netz(f, netz) for f in fens]
    us, them = L.eingaben(saetze_aus_fen(fens))
    assert L.werte_ganzzahlig(L.aus_datei(netz.daten), us, them).tolist() == kern
    for fen, wert in list(zip(fens, kern))[::7]:
        assert netz.wert(fen) == wert, fen


def test_die_eingaben_aus_den_saetzen_stimmen_mit_den_eingaben_aus_der_fen():
    fens = FENS + zufallsstellungen(100, 9)
    us, them = L.eingaben(saetze_aus_fen(fens))
    for fen, a, b in zip(fens, us, them):
        sicht = 0 if fen.split()[1] == "w" else 1
        assert sorted(x for x in a if x < 768) == N.eingaben(fen, sicht)
        assert sorted(x for x in b if x < 768) == N.eingaben(fen, sicht ^ 1)


def test_fen_aus_satz_ist_die_umkehrung():
    for fen in FENS:
        assert L.fen_aus_satz(saetze_aus_fen([fen])[0]).split()[:2] == fen.split()[:2]


def test_die_abschneidung_geht_zur_null_hin_und_die_grenze_greift():
    netz = NETZE[-1]
    werte = [netz.wert(f) for f in zufallsstellungen(200, 4)]
    assert min(werte) == -N.GRENZE and max(werte) == N.GRENZE
    for seite in ("w", "b"):   # ein Netz, das nur aus dem Achsenabschnitt besteht: -1 wird zu 0, nicht zu -1
        winzig = N.Netz.lesen(N.schreiben(1, [0] * 768, [0], [0, 0], -1))
        fen = f"4k3/8/8/8/8/8/8/4K3 {seite} - - 0 1"
        assert A.bewerte_netz(fen, winzig) == 0 == winzig.wert(fen)


@pytest.mark.parametrize("nummer", [len(C.NETZE) - 1, len(C.NETZE)])
def test_fortgeschrieben_gleich_neu_ueber_den_perft_baum(nummer):
    netz = NETZE[nummer]
    for fen in (C.STELLUNGEN["rochade"][1], C.STELLUNGEN["umwandlung"][1], C.STELLUNGEN["enpassant"][1], C.STELLUNGEN["endspiel"][1]):
        stellungen, abweichungen = schachkern.netz_pruefen(fen, netz.daten, 2)
        assert abweichungen == 0
        assert stellungen == sum(schachkern.perft(fen, t) for t in range(3))
    assert schachkern.netz_pruefen(C.START, netz.daten, 3) == (1 + 20 + 400 + 8902, 0)


def test_perft_mit_eigener_referenz():
    fen = C.STELLUNGEN["rochade"][1]
    st = R.Stellung.aus_fen(fen)
    assert [R.perft(st, t) for t in range(3)] == [schachkern.perft(fen, t) for t in range(3)] == [1, 48, 2039]


@pytest.mark.parametrize("stellung", list(C.STELLUNGEN))
def test_fortschreiben_in_python_fuer_jeden_zug(stellung):
    fen = C.STELLUNGEN[stellung][1]
    netz = A.netz(C.NETZ_GROSS)
    acc = netz.akkumulator(fen)
    st = R.Stellung.aus_fen(fen)
    for zug, neu in R.legale(st):
        uci = R.uci(zug)
        nach = schachkern.stand(fen, [uci])["fen"]
        assert netz.fortschreiben(acc, fen, uci) == netz.akkumulator(nach), uci
        # dieselben Figuren wie in der eigenen Zugausführung der Referenz
        erwartet = sorted([(f, R.name(q), -1) for q, f in st.brett.items() if neu.brett.get(q) != f]
                          + [(f, R.name(q), 1) for q, f in neu.brett.items() if st.brett.get(q) != f])
        assert sorted((a.figur, a.feld, a.vorzeichen) for a in N.aenderungen(fen, uci)) == erwartet, uci


@pytest.mark.parametrize("fen", [C.START, C.STELLUNGEN["rochade"][1], C.STELLUNGEN["endspiel"][1], C.ZWOELF[4]])
def test_suche_fortschreibend_wie_neu_rechnend(fen):
    netz = A.netz(C.NETZ_GROSS)
    for tiefe in (1, 3, 4):
        a, b = A.suche(fen, tiefe, netz, False), A.suche(fen, tiefe, netz, True)
        for feld in ("zug", "wert", "tiefe", "knoten", "ruheknoten", "variante", "verlauf"):
            assert a[feld] == b[feld], (feld, tiefe)
        assert a["statistik"]["netz_bewertungen"] == b["statistik"]["netz_bewertungen"]
