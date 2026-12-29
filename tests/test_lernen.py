"""Das Trainingsskript: Ziele von Hand, Gradient gegen Differenzenquotienten, Runden ins Netzformat und Aufteilung der Daten."""

import numpy as np
import pytest

import nnk_netz as N
from tools import lernen as L


def _satz(n):
    saetze = np.zeros(n, L.SATZ)
    for i in range(n):
        saetze[i]["brett"][[4, 60, 8 + i % 8, 48 + (3 * i) % 8]] = [6, 14, 1, 9]     # Ke1, ke8, ein weißer und ein schwarzer Bauer
    return saetze


def test_ziele_von_hand():
    saetze = _satz(2)
    saetze["erg"] = [2, 2]
    saetze["wert"] = [400, 400]       # Sicht Weiß: Sigmoide(400) = 1/(1+0,1) = 10/11
    saetze["seite"] = [0, 1]
    ziel, ergebnis = L.ziele(saetze)
    assert ziel[0] == pytest.approx(0.5 + 0.5 * 10 / 11, abs=1e-6) and ziel[1] == pytest.approx(1 - ziel[0], abs=1e-6)
    assert ergebnis.tolist() == [1.0, 0.0]


def test_sigmoide_von_hand():
    assert L.sigmoide(0) == 0.5 and L.sigmoide(400) == pytest.approx(10 / 11) and L.sigmoide(-400) == pytest.approx(1 / 11)


def test_gradient_stimmt_mit_differenzenquotienten():
    menge = L.Menge(_satz(6))
    menge.ziel = np.linspace(0.1, 0.9, 6).astype(np.float32)
    rng = np.random.default_rng(3)
    h = 3
    w = rng.standard_normal((L.LEER + 1, h)) * 0.2
    w[L.LEER] = 0
    p = [w, np.full(h, 0.4), rng.standard_normal(2 * h) * 0.5, np.array([0.1])]

    def verlust():
        xa, xb = L._matrix(menge.us, np.ones(6 * 32)), L._matrix(menge.them, np.ones(6 * 32))
        y = L.vorwaerts(p, xa, xb)[3]
        return float(np.mean((1 / (1 + 10 ** -y) - menge.ziel) ** 2))

    grad = L.gradient(p, menge.us, menge.them, menge.ziel, 6)
    nummern = [N.merkmal("K", "e1", 0), N.merkmal("P", "a2", 0), N.merkmal("P", "a2", 1)]
    stellen = [(0, (i, j)) for i in nummern for j in range(h)] + [(1, (j,)) for j in range(h)] + [(2, (j,)) for j in range(2 * h)] + [(3, (0,))]
    for welches, ort in stellen:
        alt = p[welches][ort]
        eps = 1e-6
        p[welches][ort] = alt + eps
        a = verlust()
        p[welches][ort] = alt - eps
        b = verlust()
        p[welches][ort] = alt
        assert grad[welches][ort] == pytest.approx((a - b) / (2 * eps), abs=1e-4), (welches, ort)


def test_runden_in_das_netzformat():
    p = [np.zeros((L.LEER + 1, 2), np.float32), np.array([0.2, -0.001], np.float32), np.array([0.5, 1.0, -1.0, 0.0], np.float32),
         np.array([0.25], np.float32)]
    p[0][5] = [1.0, -0.5]
    netz = L.runde(p)
    assert netz["w"][5].tolist() == [255, -128] and netz["b"].tolist() == [51, 0] and netz["out"].tolist() == [32, 64, -64, 0]
    assert netz["ob"] == 255 * 64 // 4
    gelesen = L.aus_datei(L.netzdatei(netz))
    assert gelesen["w"].tolist() == netz["w"].tolist() and gelesen["ob"] == netz["ob"]


def test_training_und_pruefdaten_ueberschneiden_sich_nicht():
    saetze = np.zeros(100, L.SATZ)
    saetze["partie"] = np.repeat(np.arange(0, 5000, 100), 2)
    dev, pruef = L.teile_block_null(saetze)
    assert (dev["partie"] < 2500).all() and (pruef["partie"] >= 2500).all()
    assert not set(dev["partie"].tolist()) & set(pruef["partie"].tolist())


def test_stufen():
    assert L.stufen(1) == [1] and L.stufen(4) == [1, 2, 4] and L.stufen(5) == [1, 2, 5] and L.stufen(9) == [1, 2, 4, 9]
    assert L.stufen(8) == [1, 2, 4, 8] and L.stufen(12) == [1, 2, 4, 8, 12]


def test_die_abgelegten_stellungen_sind_getrennt():
    pruef = L.lade_saetze(L.ERGEBNIS / "pruef.bin.gz")
    probe = L.lade_saetze(L.ERGEBNIS / "probe.bin.gz")
    assert len(pruef) > 1000 and len(probe) > 1000 and (pruef["partie"] >= 2500).all()
    # verschiedene Blöcke: keine Stellung in beiden (bis auf zufällige Wiederholungen in Eröffnungen)
    a = {bytes(s["brett"]) + bytes([s["seite"]]) for s in pruef}
    b = {bytes(s["brett"]) + bytes([s["seite"]]) for s in probe}
    assert len(a & b) < 0.02 * len(a)
