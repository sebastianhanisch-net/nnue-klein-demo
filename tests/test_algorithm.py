"""Anbindung an den Rechenkern, die festen Stellungen und die Zählung der Rechenschritte."""

import pytest
import schachkern

import nnk_algorithm as A
import nnk_constants as C
import nnk_netz as N
from schach_brett import lies_fen


@pytest.mark.parametrize("stellung", list(C.STELLUNGEN))
def test_jede_stellung_ist_spielbar_und_ihr_zug_erlaubt(stellung):
    _, fen, zug = C.STELLUNGEN[stellung]
    assert A.stand(stellung)["ende"] is None and zug in schachkern.stand(fen)["legal"]


def test_die_voreingestellten_zuege_aendern_die_angekuendigte_zahl_von_eingaben():
    anzahl = {k: len(N.aenderungen(fen, zug)) for k, (_, fen, zug) in C.STELLUNGEN.items()}
    assert anzahl == {"start": 2, "schlag": 3, "rochade": 4, "umwandlung": 3, "enpassant": 3, "ohne_dame": 2, "endspiel": 3}


def test_zwoelf_stellungen():
    assert len(set(C.ZWOELF)) == 12 and all(schachkern.stand(f)["ende"] is None for f in C.ZWOELF)


def test_netz_bewertung_braucht_eine_netzdatei():
    with pytest.raises(ValueError):
        schachkern.bewerte(C.START, "eval=netz")


@pytest.mark.parametrize("bloecke", C.NETZE)
def test_jedes_netz_hat_die_angegebene_breite(bloecke):
    assert A.netz(bloecke).h == C.LERNKURVE["h"]


def test_zaehlung_von_hand_bei_tiefe_1():
    # Tiefe 1 ohne Ruhesuche wäre ein Zug je Blatt; hier mit allen Techniken: nur Beziehungen prüfen
    netz = A.netz(C.NETZ_GROSS)
    z = A.zaehlung([C.START], 1, netz)
    assert z["gleich"] and z["stellungen"] == 1 and z["bewertungen"] > 0
    assert z["fort_gesamt"] == 2 * z["fort"] - len(lies_fen(C.START))
    assert z["fort"] >= len(lies_fen(C.START))          # mindestens das volle Rechnen der Ausgangsstellung
    # beim Neurechnen: einmal die Ausgangsstellung und je Bewertung höchstens 32 Figuren
    assert z["neu"] <= 32 * (z["bewertungen"] + 1)


def test_zaehlung_addiert_ueber_stellungen():
    netz = A.netz(C.NETZ_GROSS)
    a, b = C.ZWOELF[0], C.ZWOELF[1]
    einzeln = [A.zaehlung([f], 2, netz) for f in (a, b)]
    beide = A.zaehlung([a, b], 2, netz)
    for k in ("stellungen", "bewertungen", "fort", "fort_gesamt", "neu"):
        assert beide[k] == einzeln[0][k] + einzeln[1][k]


ZYKLUS = ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1")      # Springer hin und her: noch ein Zug, dann dreimal dieselbe Stellung


def test_die_suche_bekommt_die_gespielten_zuege_und_sieht_die_wiederholung():
    # Schwarz fehlt die Dame. Mit den gespielten Zügen rettet Sg8 das Remis; aus der Stellung allein steht Schwarz deutlich schlechter.
    netz = A.netz(C.NETZ_GROSS)
    fen = C.STELLUNGEN["ohne_dame"][1]
    nach = schachkern.stand(fen, list(ZYKLUS))["fen"]
    mit = A.suche(fen, 2, netz, False, ZYKLUS)
    assert (mit["zug"], mit["wert"]) == ("f6g8", 0)
    assert A.suche(nach, 2, netz, False)["wert"] < -100
    z = A.zaehlung([fen], 2, netz, ZYKLUS)
    assert z["gleich"] and z["fort_gesamt"] == 2 * z["fort"] - len(lies_fen(nach))
