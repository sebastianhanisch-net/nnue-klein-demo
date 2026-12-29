"""AppTest: Standard, jedes Preset, jede Stellung, jedes Netz, jeder Knopf, Ziehen, Spielende, Permalink."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import nnk_constants as C

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**adresse) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in adresse.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _werte(at):
    return [m.value for m in at.metric]


def test_start_zeigt_stillen_zug_und_fortschreiben():
    at = _app()
    h = C.LERNKURVE["h"]
    assert _werte(at)[:3] == ["768", "32", "2"]
    assert _werte(at)[3:6] == [f"{4 * h}", f"{64 * h:,}".replace(",", "."), str(h)]
    assert any("Fortgeschrieben und neu gerechnet ergeben" in s.value for s in at.success)
    assert any("Der Zug ändert je Sicht nur 2 von 768 Eingaben" in s.value for s in at.success)
    assert any("Zug, Wert und Knotenzahl sind in beiden Fällen dieselben" in s.value for s in at.success)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception and at.metric


@pytest.mark.parametrize("stellung", list(C.STELLUNGEN))
def test_jede_stellung_laeuft(stellung):
    at = _app()
    at.sidebar.selectbox(key="stellung_select").set_value(stellung).run()
    assert not at.exception
    assert any("Welchen Zug" in s.label for s in at.selectbox)


@pytest.mark.parametrize("bloecke", list(C.NETZE))
def test_jedes_netz_laeuft(bloecke):
    at = _app(netz=str(bloecke), pos="ohne_dame")
    assert at.sidebar.selectbox(key="netz_select").value == bloecke


@pytest.mark.parametrize("tiefe", [C.TIEFE_MIN, C.TIEFE_MAX])
def test_tiefe_an_den_grenzen(tiefe):
    assert _app(tiefe=str(tiefe), pos="rochade")


def test_jeder_knopf_im_hauptbereich_laeuft():
    anzahl = len(_app().main.button)
    for i in range(anzahl):
        at = _app()
        if at.main.button[i].disabled:
            continue
        at.main.button[i].click().run()
        assert not at.exception


def test_zug_ausfuehren_und_zurueck():
    at = _app()
    at.button(key="nnk_ziehen").click().run()
    assert any("Gespielt:" in c.value and "Sg1–f3" in c.value for c in at.caption)
    at.button(key="nnk_zurueck").click().run()
    assert not any("Gespielt:" in c.value for c in at.caption)


def test_die_suche_der_app_zaehlt_die_wiederholung():
    at = _app(pos="ohne_dame")
    at.session_state["nnk_zuege"] = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]
    at.run()
    assert not at.exception
    assert next(s for s in at.main.selectbox if s.label.startswith("Welchen Zug")).value == "f6g8"     # Schwarz rettet sich ins Remis


def test_umwandlung_ausfuehren_und_von_vorn():
    at = _app(pos="umwandlung")
    at.button(key="nnk_ziehen").click().run()
    assert not at.exception
    at.button(key="nnk_vorn").click().run()
    assert at.metric


@pytest.mark.parametrize("zuege,meldung", [
    (["f2f3", "e7e5", "g2g4", "d8h4"], "Schachmatt"),
    (["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"], "Dreimal dieselbe Stellung"),
])
def test_spielende_zeigt_meldung_und_keinen_zug(zuege, meldung):
    at = _app()
    at.session_state["nnk_zuege"] = zuege
    at.run()
    assert not at.exception
    assert any(meldung in i.value for i in at.info) and any("Am Ende einer Partie" in i.value for i in at.info)
    assert not any(b.key == "nnk_ziehen" for b in at.button)


def test_viele_zuege_in_folge_ausfuehren():
    at = _app(pos="umwandlung")
    for _ in range(12):
        if not any(b.key == "nnk_ziehen" for b in at.button):
            break
        at.button(key="nnk_ziehen").click().run()
        assert not at.exception


def test_permalink_begrenzt_und_uebergeht_unsinn():
    at = _app(tiefe="99", pos="gibtsnicht", netz="vielleicht")
    assert at.sidebar.slider(key="tiefe_slider").value == C.TIEFE_MAX
    assert at.sidebar.selectbox(key="stellung_select").value == "start"
    assert at.sidebar.selectbox(key="netz_select").value == C.NETZ_GROSS
