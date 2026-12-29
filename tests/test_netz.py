"""Netzformat, Eingabenummern und ein von Hand gerechnetes Mini-Netz."""

import pytest
import schachkern

import nnk_netz as N

KOENIGE = "4k3/8/8/8/8/8/8/4K3 w - - 0 1"


def test_eingabenummern_von_hand():
    # Weißer Bauer a2 aus Sicht Weiß: eigene Figur (Gruppe 0), Art Bauer (0), Feld a2 = 8
    assert N.merkmal("P", "a2", 0) == 8
    # derselbe Bauer aus Sicht Schwarz: fremde Figur (Gruppe 6), Brett gespiegelt: a2 -> a7 = 48
    assert N.merkmal("P", "a2", 1) == 6 * 64 + 48
    # schwarzer König e8 aus Sicht Schwarz: eigene Figur, Gruppe 5, Feld e8 gespiegelt = e1 = 4
    assert N.merkmal("k", "e8", 1) == 5 * 64 + 4
    assert N.merkmal("q", "h8", 0) == 10 * 64 + 63


def test_eingaben_der_startstellung_sind_32_und_in_beiden_sichten_gleich():
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert len(N.eingaben(start, 0)) == 32 and N.eingaben(start, 0) == N.eingaben(start, 1)


def test_eingabe_name_ist_die_umkehrung():
    for sicht in (0, 1):
        for figur, feld in (("P", "a2"), ("n", "c6"), ("Q", "h5"), ("k", "e8")):
            text = N.eingabe_name(N.merkmal(figur, feld, sicht), sicht)
            assert text.endswith(f" {feld}") and N.ART_NAMEN[figur.lower()] in text
            assert text.startswith("eigen" if (figur.isupper()) == (sicht == 0) else "fremd")


def test_aenderungen_je_zugart():
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert [(a.feld, a.vorzeichen) for a in N.aenderungen(fen, "g1f3")] == [("g1", -1), ("f3", 1)]
    assert len(N.aenderungen("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8q")) == 3   # Bauer und Turm aus, Dame an
    assert len(N.aenderungen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1")) == 4     # König und Turm
    assert len(N.aenderungen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6")) == 3       # Bauer weg, geschlagener weg, Bauer an


def test_von_hand_mini_netz_mit_einem_neuron():
    # H = 1: nur die beiden Könige. Weißer König e1 = Eingabe 5*64+4 = 324 aus Sicht Weiß, schwarzer König e8 = 11*64+60 = 764.
    w = [0] * 768
    w[324], w[764] = 100, 30
    # aus Sicht Schwarz: eigener König e1 (gespiegelt) = 324, fremder König e8 = 764: dieselben Nummern
    netz = N.Netz.lesen(N.schreiben(1, w, [5], [64, -32], 255 * 64))
    assert netz.akkumulator(KOENIGE) == [[135], [135]]
    # (255*64 + 135*64 - 135*32) * 400 // (255*64) = (16320 + 4320) * 400 // 16320 = 505 (abgeschnitten)
    assert netz.wert(KOENIGE) == 20640 * 400 // 16320 == 505
    assert schachkern.bewerte(KOENIGE, "eval=netz", netz=netz.daten) == 505


def test_lesen_und_schreiben_sind_umkehrbar():
    netz = N.Netz.lesen(N.schreiben(2, list(range(-768, 768)), [1, -2], [3, 4, 5, 6], -7))
    assert (netz.h, netz.w[0], netz.w[-1], netz.b, netz.out, netz.ob) == (2, -768, 767, (1, -2), (3, 4, 5, 6), -7)
    assert netz.spalte(1) == (-766, -765)


@pytest.mark.parametrize("daten", [b"", b"NN02" + bytes(20), b"NN01" + bytes(4), b"NN01\x01\x00\x00\x00" + bytes(10)])
def test_kaputte_dateien_werden_abgelehnt(daten):
    with pytest.raises(ValueError):
        N.Netz.lesen(daten)


def test_operationen():
    assert N.operationen(2, 64) == 256 and N.operationen(32, 64) == 4096
