"""Trainiert das kleine Netz (768 → H je Sicht → 1) aus Partien der vollen Engine gegen sich selbst, mit NumPy und SciPy.

    python tools/lernen.py                   # Lernkurve über die Datenmenge (1, 2, 4 … Blöcke bis zu allen vorhandenen)
    python tools/lernen.py --daten <ordner>  # Lerndaten liegen woanders
    python tools/lernen.py --bloecke 3       # nur bis zu 3 Trainingsblöcke

Lerndaten: `block_??.bin` (72 Byte je Stellung, Format in `kern/src/daten.rs`), je Block 5.000 Partien, erzeugt mit `erzeugen.py`; sie liegen
wegen ihrer Größe nicht im Repo (Vorgabe: daten/, anlegen mit `python tools/erzeugen.py daten 9 4`). Aufteilung:

* **Block 0 wird nie zum Lernen benutzt.** Von seinen Partien 0 bis 2.499 bildet jede fünfte Stellung die *Entwicklungsmenge* (sie bestimmt, wann
  das Training endet), von den Partien 2.500 bis 4.999 jede fünfte Stellung die *Prüfmenge* (nur zum Messen). Die Prüfmenge liegt als `messung/pruef.bin.gz` im Repo.
* **Training:** die Blöcke 1 bis N. Jede zehnte Stellung aus Block 1 liegt als `messung/probe.bin.gz` im Repo (Fehler auf Lernstellungen).

Ziel je Stellung: halb das Partieergebnis, halb der Suchwert (durch die Sigmoide in „erwartete Punkte“ umgerechnet). Nach dem Training
werden die Zahlen auf ganze Zahlen gerundet (Format "NN01" wie im Rechenkern) und als `messung/netz_<N>.nn` gespeichert, das Netz der
größten Datenmenge zusätzlich als `messung/netz.nn`. Alle Fehlerzahlen werden mit dem gerundeten Netz in ganzen Zahlen gerechnet."""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")   # BLAS einfädig: gerechnet wird mit vier eigenen Threads (vor dem Import von NumPy)

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import nnk_netz as N  # noqa: E402

DATEN = ROOT / "daten"
ERGEBNIS = ROOT / "messung"

SATZ = np.dtype([("brett", "u1", 64), ("seite", "u1"), ("erg", "u1"), ("wert", "<i2"), ("partie", "<u4")])
LEER = 768                  # Auffüll-Eingabe (Gewichte bleiben null)
H = 64                      # Breite der ersten Schicht je Sicht
STAPEL = 8192
LERNRATE = 0.004
ZERFALL = 0.3               # Gewichtszerfall gegen das Auswendiglernen
EPOCHEN_MAX = 60
FAEDEN = 4                  # höchstens vier Rechen-Threads
HALBIERUNGEN = 3
SEED = 1                    # Zufall nur für Startwerte, Mischreihenfolge und Spiegeln; keine Messgröße der App


# ---------- Daten lesen ----------


def lade_saetze(pfad: Path) -> np.ndarray:
    pfad = Path(pfad)
    roh = gzip.decompress(pfad.read_bytes()) if pfad.suffix == ".gz" else pfad.read_bytes()
    return np.frombuffer(roh, dtype=SATZ)


def eingaben(saetze: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Eingaben der Seite am Zug, Eingaben des Gegners), je (Stellungen × 32) Nummern 0 bis 767, aufgefüllt mit LEER."""
    brett = saetze["brett"]
    zeile, feld = np.nonzero(brett)
    figur = brett[zeile, feld].astype(np.int32)
    art, farbe = (figur & 7) - 1, figur >> 3
    start = np.searchsorted(zeile, np.arange(len(saetze)))
    stelle = np.arange(len(zeile)) - start[zeile]
    aus = []
    for sicht in (0, 1):
        nummer = ((farbe != sicht) * 6 + art) * 64 + (feld ^ 56 if sicht else feld)
        tab = np.full((len(saetze), 32), LEER, np.int32)
        tab[zeile, stelle] = nummer
        aus.append(tab)
    schwarz = saetze["seite"].astype(bool)[:, None]
    return np.where(schwarz, aus[1], aus[0]), np.where(schwarz, aus[0], aus[1])


def sigmoide(cp):
    """Erwartete Punkte zu einem Wert in Hundertstelbauern (Skala 400 wie in der Engine)."""
    return 1.0 / (1.0 + np.power(10.0, -np.asarray(cp, dtype=np.float64) / 400.0))


def ziele(saetze: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Ziel beim Lernen, Partieergebnis), beide als erwartete Punkte aus Sicht der Seite am Zug."""
    ergebnis = saetze["erg"].astype(np.float64) / 2.0                     # Sicht Weiß
    ziel = 0.5 * ergebnis + 0.5 * sigmoide(saetze["wert"])                # Sicht Weiß
    schwarz = saetze["seite"] == 1
    return (np.where(schwarz, 1 - ziel, ziel).astype(np.float32), np.where(schwarz, 1 - ergebnis, ergebnis).astype(np.float32))


class Menge:
    def __init__(self, saetze: np.ndarray):
        self.saetze = saetze
        self.us, self.them = eingaben(saetze)
        self.ziel, self.ergebnis = ziele(saetze)

    def __len__(self):
        return len(self.saetze)


def bloecke(ordner: Path) -> list[Path]:
    pfade = sorted(Path(ordner).glob("block_??.bin"))
    if not pfade or pfade[0].name != "block_00.bin":
        raise SystemExit(f"Keine Lerndaten in {ordner} (block_00.bin fehlt)")
    return pfade


def teile_block_null(saetze: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Entwicklungsmenge: jede fünfte Stellung der Partien 0 bis 2.499, Prüfmenge: jede fünfte Stellung der Partien ab 2.500)."""
    return saetze[saetze["partie"] < 2500][::5], saetze[saetze["partie"] >= 2500][::5]


# ---------- Rechnen ----------


def _matrix(tab: np.ndarray, werte: np.ndarray) -> sp.csr_matrix:
    n = len(tab)
    return sp.csr_matrix((werte[: n * 32], tab.ravel(), np.arange(0, 32 * n + 1, 32)), shape=(n, LEER + 1))


class Adam:
    def __init__(self, parameter):
        self.p, self.t = parameter, 0
        self.m = [np.zeros_like(x) for x in parameter]
        self.v = [np.zeros_like(x) for x in parameter]

    def schritt(self, gradienten, lr):
        self.t += 1
        k1, k2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for x, g, m, v in zip(self.p, gradienten, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            x -= (lr / k1) * m / (np.sqrt(v / k2) + 1e-8)


def vorwaerts(p, xa, xb):
    w, b, out, ob = p
    h = len(b)
    a_us, a_them = xa @ w + b, xb @ w + b
    s = np.concatenate([np.clip(a_us, 0, 1), np.clip(a_them, 0, 1)], axis=1)
    return a_us, a_them, s, s @ out[:2 * h] + ob[0]


def gradient(p, us: np.ndarray, them: np.ndarray, ziel: np.ndarray, stapel: int) -> list[np.ndarray]:
    """Anteil eines Teilstapels am Gradienten des mittleren quadratischen Fehlers über den ganzen Stapel."""
    h = len(p[1])
    werte = np.ones(len(us) * 32, np.float32)
    xa, xb = _matrix(us, werte), _matrix(them, werte)
    a_us, a_them, s, y = vorwaerts(p, xa, xb)
    erwartet = 1.0 / (1.0 + np.power(10.0, -y))
    dy = (2 * (erwartet - ziel) * erwartet * (1 - erwartet) * np.log(10) / stapel).astype(np.float32)
    d_us = dy[:, None] * p[2][None, :h] * ((a_us > 0) & (a_us < 1))
    d_them = dy[:, None] * p[2][None, h:] * ((a_them > 0) & (a_them < 1))
    g_w = np.asarray(xa.T @ d_us + xb.T @ d_them, np.float32)
    g_w[LEER] = 0
    return [g_w, (d_us + d_them).sum(axis=0), s.T @ dy, np.array([dy.sum()], np.float32)]


def trainiere(menge: Menge, entwicklung: Menge, h: int = H, lr: float = LERNRATE, zerfall: float = ZERFALL, stapel: int = STAPEL,
              spiegeln: bool = True, seed: int = SEED, melde=print) -> dict:
    """Trainiert, bis der Fehler auf der Entwicklungsmenge nicht mehr sinkt (Lernrate dann halbieren, nach drei Halbierungen Ende).
    Gespeichert wird der beste Stand, gemessen mit dem gerundeten Netz."""
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((LEER + 1, h)) * 0.05).astype(np.float32)
    w[LEER] = 0
    p = [w, np.full(h, 0.2, np.float32), (rng.standard_normal(2 * h) * 0.1).astype(np.float32), np.zeros(1, np.float32)]
    opt = Adam(p)
    bester, beste, ohne_gewinn, halbierungen, verlauf = None, 1e9, 0, 0, []
    rate = lr
    rechner = ThreadPoolExecutor(FAEDEN)   # NumPy und SciPy geben die Interpretersperre beim Rechnen frei
    for epoche in range(1, EPOCHEN_MAX + 1):
        start = time.time()
        mischung = rng.permutation(len(menge))
        for i in range(0, len(menge) - stapel + 1, stapel):
            idx = mischung[i: i + stapel]
            us, them = menge.us[idx], menge.them[idx]
            if spiegeln:    # jede Stellung mit Wahrscheinlichkeit 1/2 links-rechts gespiegelt (Feld ^ 7)
                dreh = (rng.random(len(idx)) < 0.5)[:, None] * 7
                us, them = np.where(us < LEER, us ^ dreh, us), np.where(them < LEER, them ^ dreh, them)
            stueck = stapel // FAEDEN
            teile = list(rechner.map(lambda k: gradient(p, us[k: k + stueck], them[k: k + stueck], menge.ziel[idx[k: k + stueck]], stapel),
                                     range(0, stapel, stueck)))
            opt.schritt([sum(g[j] for g in teile) for j in range(4)], rate)
            p[0] *= 1 - rate * zerfall
            p[2] *= 1 - rate * zerfall
            np.clip(p[0], -127, 127, out=p[0])
        netz = runde(p)
        fehler = mittlerer_fehler(netz, entwicklung)[0]
        verlauf.append(fehler)
        melde(f"  Epoche {epoche:2d}: Entwicklung {fehler:.5f}  Lernrate {rate:.5f}  {time.time() - start:.1f} s")
        if fehler < beste - 2e-5:
            bester, beste, ohne_gewinn = netz, fehler, 0
        else:
            ohne_gewinn += 1
            if ohne_gewinn >= 2:
                halbierungen, ohne_gewinn = halbierungen + 1, 0
                if halbierungen > HALBIERUNGEN:
                    break
                rate /= 2
    return {"netz": bester, "epochen": len(verlauf), "entwicklung": beste}


# ---------- Runden und in ganzen Zahlen rechnen ----------


def runde(p) -> dict:
    """Gleitkommazahlen -> ganze Zahlen des Netzformats."""
    w, b, out, ob = p
    return {
        "h": len(b),
        "w": np.clip(np.rint(w[:LEER] * N.QA), -32768, 32767).astype(np.int64),
        "b": np.clip(np.rint(b * N.QA), -32768, 32767).astype(np.int64),
        "out": np.clip(np.rint(out * N.QB), -32768, 32767).astype(np.int64),
        "ob": int(np.rint(ob[0] * N.QA * N.QB)),
    }


def netzdatei(netz: dict) -> bytes:
    return N.schreiben(netz["h"], netz["w"].ravel().tolist(), netz["b"].tolist(), netz["out"].tolist(), netz["ob"])


def aus_datei(daten: bytes) -> dict:
    netz = N.Netz.lesen(daten)
    return {"h": netz.h, "w": np.array(netz.w, np.int64).reshape(LEER, netz.h), "b": np.array(netz.b, np.int64),
            "out": np.array(netz.out, np.int64), "ob": netz.ob}


def werte_ganzzahlig(netz: dict, us: np.ndarray, them: np.ndarray, stapel: int = 20_000) -> np.ndarray:
    """Netzwerte in Hundertstelbauern (Sicht am Zug) in ganzen Zahlen, dieselbe Rechnung wie im Rechenkern."""
    w = np.vstack([netz["w"], np.zeros((1, netz["h"]), np.int64)])
    h = netz["h"]
    aus = np.empty(len(us), np.int64)
    for i in range(0, len(us), stapel):
        x = [_matrix(t[i: i + stapel], np.ones(32 * len(t[i: i + stapel]), np.int64)) for t in (us, them)]
        a = [np.clip(xi @ w + netz["b"], 0, N.QA) for xi in x]
        summe = netz["ob"] + a[0] @ netz["out"][:h] + a[1] @ netz["out"][h:]
        zaehler = summe * N.SKALA
        aus[i: i + stapel] = np.clip(np.sign(zaehler) * (np.abs(zaehler) // (N.QA * N.QB)), -N.GRENZE, N.GRENZE)
    return aus


def mittlerer_fehler(netz: dict, menge: Menge) -> tuple[float, float]:
    """(Fehler gegen das Lernziel, Fehler gegen das Partieergebnis allein) als mittlere quadratische Abweichung der erwarteten Punkte."""
    erwartet = sigmoide(werte_ganzzahlig(netz, menge.us, menge.them))
    return float(np.mean((erwartet - menge.ziel) ** 2)), float(np.mean((erwartet - menge.ergebnis) ** 2))


# ---------- Vergleich: Handbewertung ----------


def fen_aus_satz(satz) -> str:
    zeichen = " PNBRQK"
    reihen = []
    for r in range(7, -1, -1):
        reihe, leer = "", 0
        for f in range(8):
            p = int(satz["brett"][r * 8 + f])
            if p == 0:
                leer += 1
                continue
            z = zeichen[p & 7]
            reihe += (str(leer) if leer else "") + (z.lower() if p >> 3 else z)
            leer = 0
        reihen.append(reihe + (str(leer) if leer else ""))
    return "/".join(reihen) + (" b" if satz["seite"] else " w") + " - - 0 1"


def handwerte(menge: Menge) -> np.ndarray:
    """Statische Handbewertung des Rechenkerns (alle Merkmale), Sicht am Zug."""
    import schachkern

    return np.array([schachkern.bewerte(fen_aus_satz(s), "eval=full") for s in menge.saetze], np.int64)


def hand_fehler(werte: np.ndarray, menge: Menge, k: float) -> tuple[float, float]:
    erwartet = sigmoide(k * werte)
    return float(np.mean((erwartet - menge.ziel) ** 2)), float(np.mean((erwartet - menge.ergebnis) ** 2))


def passendes_k(werte: np.ndarray, menge: Menge) -> float:
    """Faktor, mit dem die Handbewertung die Lernziele am besten trifft (auf Lernstellungen bestimmt, nicht auf der Prüfmenge)."""
    ks = np.linspace(0.3, 2.5, 111)
    return float(round(ks[int(np.argmin([hand_fehler(werte, menge, k)[0] for k in ks]))], 2))


# ---------- Lauf ----------


def stufen(n: int) -> list[int]:
    """1, 2, 4, 8 … und die größte vorhandene Zahl an Trainingsblöcken. Eine Zweierpotenz, die ihr näher als um das Anderthalbfache kommt,
    entfällt: Der letzte Schritt der Kurve soll groß genug sein, um etwas über ihre Steigung zu sagen."""
    aus = [2 ** i for i in range(8) if 1.5 * 2 ** i <= n]
    return aus + [n]


def _gz(daten: bytes) -> bytes:
    return gzip.compress(daten, 9, mtime=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--daten", default=str(DATEN))
    ap.add_argument("--bloecke", type=int, default=0, help="höchstens so viele Trainingsblöcke (0 = alle vorhandenen)")
    ap.add_argument("--breiten", default="16,64,128", help="Breiten H zum Vergleich")
    ap.add_argument("--breiten-bloecke", type=int, default=0, help="Datenmenge für den Breitenvergleich (0 = größte)")
    ap.add_argument("--vorhanden", action="store_true", help="schon gespeicherte Netze nicht neu trainieren")
    args = ap.parse_args()
    pfade = bloecke(Path(args.daten))
    training_pfade = pfade[1:]
    if args.bloecke:
        training_pfade = training_pfade[: args.bloecke]
    dev_saetze, pruef_saetze = teile_block_null(lade_saetze(pfade[0]))
    probe_saetze = lade_saetze(training_pfade[0])[::10]
    ERGEBNIS.mkdir(exist_ok=True)
    (ERGEBNIS / "pruef.bin.gz").write_bytes(_gz(pruef_saetze.tobytes()))
    (ERGEBNIS / "probe.bin.gz").write_bytes(_gz(probe_saetze.tobytes()))
    dev, pruef, probe = Menge(dev_saetze), Menge(pruef_saetze), Menge(probe_saetze)

    hand_pruef, hand_probe = handwerte(pruef), handwerte(probe)
    k = passendes_k(hand_probe, probe)
    hand = dict(zip(("pruef", "pruef_ergebnis"), hand_fehler(hand_pruef, pruef, k)))
    hand["probe"], hand["probe_ergebnis"] = hand_fehler(hand_probe, probe, k)
    print(f"Handbewertung: K = {k}, Fehler Prüfmenge {hand['pruef']:.5f}, Lernstellungen {hand['probe']:.5f}", flush=True)

    ergebnis = {"h": H, "stapel": STAPEL, "lernrate": LERNRATE, "zerfall": ZERFALL, "k_hand": k, "hand": hand,
                "pruef_stellungen": len(pruef), "probe_stellungen": len(probe), "entwicklung_stellungen": len(dev), "stufen": []}

    def hole(datei: Path, n: int, h: int) -> dict:
        if args.vorhanden and datei.exists():
            return aus_datei(datei.read_bytes())
        menge = Menge(np.concatenate([lade_saetze(p) for p in training_pfade[:n]]))
        print(f"{n} Blöcke, {len(menge)} Stellungen, H = {h}", flush=True)
        netz = trainiere(menge, dev, h=h)["netz"]
        datei.write_bytes(netzdatei(netz))
        return netz

    anzahl = [len(lade_saetze(p)) for p in training_pfade]
    liste = stufen(len(training_pfade))
    for n in liste:
        netz = hole(ERGEBNIS / f"netz_{n}.nn", n, H)
        zeile = {"bloecke": n, "partien": 5000 * n, "stellungen": sum(anzahl[:n])}
        zeile["probe"], zeile["probe_ergebnis"] = mittlerer_fehler(netz, probe)
        zeile["pruef"], zeile["pruef_ergebnis"] = mittlerer_fehler(netz, pruef)
        ergebnis["stufen"].append(zeile)
        print(f"  {n} Blöcke: Lernstellungen {zeile['probe']:.5f}, Prüfmenge {zeile['pruef']:.5f}", flush=True)
    (ERGEBNIS / "netz.nn").write_bytes((ERGEBNIS / f"netz_{liste[-1]}.nn").read_bytes())

    ergebnis["breiten"] = []
    bb = args.breiten_bloecke or liste[-1]
    for h in [int(x) for x in args.breiten.split(",") if x]:
        netz = hole(ERGEBNIS / (f"netz_{bb}.nn" if h == H else f"netz_h{h}_{bb}.nn"), bb, h)
        zeile = {"h": h, "bloecke": bb, "stellungen": sum(anzahl[:bb]), "bytes": len(netzdatei(netz))}
        zeile["probe"], zeile["probe_ergebnis"] = mittlerer_fehler(netz, probe)
        zeile["pruef"], zeile["pruef_ergebnis"] = mittlerer_fehler(netz, pruef)
        ergebnis["breiten"].append(zeile)
        print(f"  H = {h}: Lernstellungen {zeile['probe']:.5f}, Prüfmenge {zeile['pruef']:.5f}", flush=True)
    (ERGEBNIS / "lernkurve.json").write_text(json.dumps(ergebnis, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("messung/lernkurve.json geschrieben", flush=True)


if __name__ == "__main__":
    main()
