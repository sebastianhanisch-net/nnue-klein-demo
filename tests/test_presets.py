"""Presets: vollständig, Werte gültig, Voreinstellung = Standardwerte."""

import pytest

import nnk_constants as C
import nnk_presets as P


def test_jedes_preset_hat_hilfe_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_liegen_in_den_grenzen():
    for preset in C.PRESETS.values():
        assert preset["stellung"] in C.STELLUNGEN and C.TIEFE_MIN <= preset["tiefe"] <= C.TIEFE_MAX and preset["netz"] in C.NETZE


def test_voreinstellung_gleich_standardwerte():
    erstes = next(iter(C.PRESETS.values()))
    assert all(erstes[k] == P.SETTING_SPECS[s].default for k, s in P.PRESET_KEYS.items())


def test_setting_specs_decken_alle_preset_schluessel():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_presets_sind_verschieden():
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_standardwerte_sind_gueltig(state_key):
    spec = P.SETTING_SPECS[state_key]
    assert spec.optionen is None or spec.default in spec.optionen
    assert spec.lo is None or spec.lo <= spec.default <= spec.hi
