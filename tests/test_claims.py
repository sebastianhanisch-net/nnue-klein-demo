"""Die Messzahlen aus README, App und Preset-Hilfen werden hier geprüft: Fehlerwerte und Rechenschritte werden neu gerechnet, von den Partien ein
Teil neu gespielt. Nicht im Test: die Zahl der Prüfstellungen, die auch im Lernstoff vorkommen (braucht die Lerndaten), und die Angaben zu
Stockfish (Quellen in der README). Die Fehler auf neuen Stellungen und auf Lernstellungen rechnet der Test auf den Stellungen aus `messung/*.bin.gz` nach;
die Netze selbst entstehen aus den Lerndaten außerhalb des Repos (tools/lernen.py)."""

import json
from pathlib import Path

import pytest

import nnk_algorithm as A
import nnk_constants as C
import nnk_evaluation as E
import nnk_netz as N
from schach_wert import zahl
from tools import lernen as L
from tools import messen

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
KURVE = C.LERNKURVE
STUFEN = KURVE["stufen"]
H = KURVE["h"]


@pytest.fixture(scope="module")
def mengen():
    return {name: L.Menge(L.lade_saetze(C.MESSUNG / f"{name}.bin.gz")) for name in ("pruef", "probe")}


@pytest.fixture(scope="module")
def hand(mengen):
    return {name: L.handwerte(m) for name, m in mengen.items()}


def test_umfang_der_gespeicherten_stellungen(mengen):
    assert len(mengen["pruef"]) == KURVE["pruef_stellungen"] and len(mengen["probe"]) == KURVE["probe_stellungen"]
    assert f"{zahl(KURVE['pruef_stellungen'])} Stellungen" in README


def test_handbewertung_fehler_und_k(mengen, hand):
    k = KURVE["k_hand"]
    assert L.passendes_k(hand["probe"], mengen["probe"]) == k
    for name, feld in (("pruef", "pruef"), ("probe", "probe")):
        ziel, ergebnis = L.hand_fehler(hand[name], mengen[name], k)
        assert ziel == pytest.approx(KURVE["hand"][feld], rel=1e-9)
        assert ergebnis == pytest.approx(KURVE["hand"][feld + "_ergebnis"], rel=1e-9)
    assert f"| Handbewertung | – | {E.fehlertext(KURVE['hand']['probe'])} | {E.fehlertext(KURVE['hand']['pruef'])} |" in README


@pytest.mark.parametrize("nummer", range(len(STUFEN)))
def test_lernkurve_neu_gerechnet_und_in_der_readme(mengen, nummer):
    s = STUFEN[nummer]
    netz = L.aus_datei((C.MESSUNG / f"netz_{s['bloecke']}.nn").read_bytes())
    for name in ("probe", "pruef"):
        ziel, ergebnis = L.mittlerer_fehler(netz, mengen[name])
        assert ziel == pytest.approx(s[name], rel=1e-9) and ergebnis == pytest.approx(s[name + "_ergebnis"], rel=1e-9)
    assert f"| {zahl(s['partien'])} | {zahl(s['stellungen'])} | {E.fehlertext(s['probe'])} | {E.fehlertext(s['pruef'])} |" in README
    assert s["partien"] == 5000 * s["bloecke"]


def test_die_saetze_zur_lernkurve():
    hand = KURVE["hand"]["pruef"]
    for a, b in zip(STUFEN, STUFEN[1:]):          # jeder Schritt senkt den Fehler, die Abnahme wird kleiner; die Prozente stehen in der README
        assert f"{zahl(a['partien'])} → {zahl(b['partien'])}" in README
        assert f"−{E.komma(100 * (1 - b['pruef'] / a['pruef']))} %" in README
    abnahmen = [1 - b["pruef"] / a["pruef"] for a, b in zip(STUFEN, STUFEN[1:])]
    assert abnahmen == sorted(abnahmen, reverse=True) and abnahmen[-1] >= 0.02          # „noch nicht flach“
    assert [s["pruef"] > hand for s in STUFEN] == [s["partien"] < 20000 for s in STUFEN]     # schlechter bis 10.000, ab 20.000 besser
    assert STUFEN[0]["probe"] < 0.85 * STUFEN[0]["pruef"]          # auf Lernstellungen weit besser als auf neuen
    assert f"K = {E.komma(KURVE['k_hand'])}" in README


def test_die_saetze_zur_breite():
    neu = [b["pruef"] for b in KURVE["breiten"]]
    lern = [b["probe"] for b in KURVE["breiten"]]
    assert max(neu) / min(neu) - 1 < 0.005          # „praktisch gleichauf“: unter einem halben Prozent
    assert lern == sorted(lern, reverse=True)       # auf Lernstellungen wird das breitere Netz besser


def test_das_netz_der_app_ist_das_der_groessten_datenmenge():
    assert (C.MESSUNG / "netz.nn").read_bytes() == (C.MESSUNG / f"netz_{C.NETZ_GROSS}.nn").read_bytes()


@pytest.mark.parametrize("nummer", range(len(KURVE["breiten"])))
def test_breiten_neu_gerechnet_und_in_der_readme(mengen, nummer):
    b = KURVE["breiten"][nummer]
    datei = C.MESSUNG / (f"netz_{b['bloecke']}.nn" if b["h"] == H else f"netz_h{b['h']}_{b['bloecke']}.nn")
    daten = datei.read_bytes()
    netz = L.aus_datei(daten)
    assert netz["h"] == b["h"] and len(daten) == b["bytes"] == 8 + 2 * (768 * b["h"] + 3 * b["h"]) + 4
    for name in ("probe", "pruef"):
        assert L.mittlerer_fehler(netz, mengen[name])[0] == pytest.approx(b[name], rel=1e-9)
    zeile = (f"| {b['h']} | {b['bytes'] // 1024} KB | {E.fehlertext(b['probe'])} | {E.fehlertext(b['pruef'])} | "
             f"{zahl(N.operationen(2, b['h']))} |")
    assert zeile in README, zeile


def test_rechenschritte_neu_gerechnet_und_in_der_readme():
    gespeichert = E.lade("rechenschritte.json")
    assert messen.rechenschritte() == gespeichert
    for z in gespeichert:
        assert z["gleich"]
        zeile = (f"| {z['tiefe']} | {zahl(z['bewertungen'])} | {zahl(N.operationen(z['fort_gesamt'], z['h']))} | "
                 f"{zahl(N.operationen(z['neu'], z['h']))} | {E.komma(E.faktor_suche(z))} |")
        assert zeile in README, zeile


def test_je_stellung_lohnt_das_fortschreiben_nur_bei_vielen_figuren():
    netz = A.netz(C.NETZ_GROSS)
    faktoren = {k: [E.faktor_suche(A.zaehlung([fen], t, netz)) for t in range(C.TIEFE_MIN, C.TIEFE_MAX + 1)]
                for k, (_, fen, _) in C.STELLUNGEN.items()}
    assert len(faktoren) == 7 and sum(len(v) for v in faktoren.values()) == 28
    voll = [f for k, v in faktoren.items() if k not in ("endspiel", "umwandlung") for f in v]
    assert len(voll) == 20 and (E.komma(min(voll)), E.komma(max(voll))) == ("2,0", "7,0")
    erste, *rest = faktoren["endspiel"]
    assert E.komma(erste) == "1,1" and all(f < 1 for f in rest) and (E.komma(min(rest)), E.komma(max(rest))) == ("0,7", "0,8")
    um = faktoren["umwandlung"]
    assert all(f < 1 for f in um) and (E.komma(min(um)), E.komma(max(um))) == ("0,3", "0,6")
    assert "zwischen 2,0 und 7,0" in README and "(0,7 bis 0,8)" in README and "(0,3 bis 0,6)" in README


def test_partien_passen_zur_datei_und_zur_readme():
    duelle = E.lade("partien.json")
    assert [(d["bloecke"], d["a"], d["b"], d["knoten"]) for d in duelle] == [(n, C.NETZ, C.HAND, C.PARTIE_KNOTEN) for n in C.NETZE]
    for d, s in zip(duelle, STUFEN):
        assert len(d["paare"]) == 200 and d["netz_sha"] == messen.pruefsumme(d["bloecke"])
        b = E.bilanz(d["paare"])
        zeile = (f"| {zahl(s['partien'])} | {b['siege']} / {b['remis']} / {b['niederlagen']} | {b['elo']:+.0f} "
                 f"({b['von']:+.0f} bis {b['bis']:+.0f}) |")
        assert zeile in README, zeile


@pytest.mark.parametrize("nummer", range(len(STUFEN)))
def test_ein_teil_der_partien_liefert_beim_neuen_spielen_dasselbe(nummer):
    d = E.lade("partien.json")[nummer]
    assert messen.partien(d["bloecke"], messen.zugfolgen()[:4], 4) == d["paare"][:4]


def test_von_hand_in_der_readme():
    # stiller Zug: 2 Eingaben, 32 Figuren
    assert N.operationen(2, H) == 4 * H and N.operationen(32, H) == 64 * H
    assert f"{zahl(4 * H)} statt {zahl(64 * H)} Additionen" in README


def test_die_presets_zeigen_was_ihre_hilfe_sagt():
    anzahl = {name: len(N.aenderungen(C.STELLUNGEN[p["stellung"]][1], C.STELLUNGEN[p["stellung"]][2])) for name, p in C.PRESETS.items()}
    assert anzahl["Ein stiller Zug (Voreinstellung)"] == 2 and anzahl["Schlagzug: drei Eingaben"] == 3
    assert anzahl["Rochade: vier Eingaben"] == 4
    # ohne schwarze Dame: beide Bewertungen sehen Weiß klar vorn
    fen = C.STELLUNGEN["ohne_dame"][1]
    assert A.bewerte_hand(fen) > 500 and A.bewerte_netz(fen, A.netz(C.NETZ_GROSS)) > 0


def test_lernkurve_json_hat_die_genannten_werte():
    daten = json.loads((C.MESSUNG / "lernkurve.json").read_text(encoding="utf-8"))
    assert daten == KURVE
