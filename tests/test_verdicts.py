"""Jeder Zweig der Verdikte mit Werten von Hand; die Elo-Rechnung an einfachen Fällen."""

import pytest

import nnk_evaluation as E


def test_zug():
    art, text = E.verdikt_zug(2, 32, 64)
    assert art == "success" and "nur 2 von 768" in text and "256 Additionen" in text and "4.096 (16,0-mal so viele)" in text


@pytest.mark.parametrize("figuren", [2, 3])
def test_zug_bei_wenigen_figuren_spart_nichts(figuren):
    art, text = E.verdikt_zug(3, figuren, 64)
    assert art == "info" and "spart das Fortschreiben nichts" in text and "nur 3 von 768" not in text


def test_suche_gleich_und_verschieden():
    z = {"bewertungen": 10, "fort_gesamt": 100, "neu": 320, "gleich": True}
    art, text = E.verdikt_suche(z, 8)
    assert art == "success" and "1.600 Additionen" in text and "5.120, also 3,2-mal" in text and "dieselben" in text
    assert E.verdikt_suche({**z, "gleich": False}, 8)[0] == "error"
    art, text = E.verdikt_suche({**z, "neu": 30}, 8)
    assert art == "info" and "lohnt sich das Fortschreiben mit Zurücknehmen nicht" in text and "mal so viele" not in text
    assert E.verdikt_suche({**z, "bewertungen": 0}, 8)[0] == "info"


def test_netzwert():
    assert "weniger als einen halben Bauern" in E.verdikt_netzwert(40, 0)[1]
    assert "um 1,5 Bauern besser" in E.verdikt_netzwert(150, 0)[1]
    assert "um 2,0 Bauern schlechter" in E.verdikt_netzwert(-100, 100)[1]


STUFEN = [{"stellungen": 200_000, "pruef": 0.05}, {"stellungen": 400_000, "pruef": 0.04}]


def test_partien_drei_zweige():
    gewinn = [{"paare": ["22", "22", "22", "22", "21"]}, {"paare": ["22", "22", "22", "21", "22"]}]
    assert E.verdikt_partien(STUFEN, gewinn)[0] == "success" and "schlägt das Netz" in E.verdikt_partien(STUFEN, gewinn)[1]
    verlust = [{"paare": ["00", "00", "00", "01", "00"]}, {"paare": ["00", "01", "00", "00", "00"]}]
    assert E.verdikt_partien(STUFEN, verlust)[0] == "warning" and "reicht es nicht" in E.verdikt_partien(STUFEN, verlust)[1]
    offen = [{"paare": ["20", "02", "11", "20"]}, {"paare": ["20", "02", "11", "02"]}]
    assert E.verdikt_partien(STUFEN, offen)[0] == "info" and "kein Unterschied" in E.verdikt_partien(STUFEN, offen)[1]


def test_lernkurve_steil_und_flach():
    steil = [{"stellungen": 1, "pruef": 0.05}, {"stellungen": 2, "pruef": 0.04}]
    flach = [{"stellungen": 1, "pruef": 0.04}, {"stellungen": 2, "pruef": 0.0399}]
    art, text = E.verdikt_lernkurve(steil, {"pruef": 0.03})
    assert art == "warning" and "noch nicht flach" in text and "um 20,0 %" in text
    art, text = E.verdikt_lernkurve(flach, {"pruef": 0.05})
    assert art == "success" and "flacht die Kurve ab" in text
    assert "vorletzten" not in E.verdikt_lernkurve(steil[:1], {"pruef": 0.05})[1]


def test_bilanz_zaehlt_partien():
    b = E.bilanz(["22", "11", "00", "21"])
    assert (b["partien"], b["siege"], b["remis"], b["niederlagen"]) == (8, 3, 3, 2)
    assert b["von"] < b["elo"] < b["bis"]


def test_bilanz_ausgeglichen_ist_null():
    assert E.bilanz(["20", "02", "11"])["elo"] == pytest.approx(0)
