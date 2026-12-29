"""Erzeugt die Lerndaten: Partien der vollen Engine gegen sich selbst.

    python tools/erzeugen.py <datenordner> <bloecke> <threads>

Je Block 5.000 Partien mit 2.000 Knoten je Zug nach je acht Zufallszügen (Zufalls-Seed 20261229 + Blocknummer); schief stehende
Eröffnungen (mehr als 1,5 Bauern bei Tiefe 4) werden verworfen. Gemerkt wird rund die Hälfte der ruhigen Stellungen (kein Schach,
kein Schlagzug, keine Umwandlung, kein Matt in Sicht) mit dem Partieergebnis. Block i hängt nur von i und dem Rechenkern ab; ein
abgebrochener Lauf wird mit dem fehlenden Block fortgesetzt. Die Blöcke liegen nicht im Repo (je rund 15 MB).
Satzformat: 72 Byte je Stellung (kern/src/daten.rs im Rechenkern `schachkern`).
"""

import sys
import time
from pathlib import Path

import schachkern

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
VOLL = "qs,order,tt,pvs,asp,nmp,lmr,chk,prune,see,eval=full,ttbits=16"
PARTIEN = 5000
KNOTEN = 2000
MASKE = (1 << 64) - 1


def splitmix(seed: int):
    s = seed & MASKE
    while True:
        s = (s + 0x9E3779B97F4A7C15) & MASKE
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASKE
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASKE
        yield z ^ (z >> 31)


def eroeffnungen(n: int, seed: int) -> list[list[str]]:
    zufall = splitmix(seed)
    aus, gesehen = [], set()
    while len(aus) < n:
        zuege, stand = [], schachkern.stand(START)
        for _ in range(8):
            if not stand["legal"]:
                break
            zuege.append(stand["legal"][next(zufall) % len(stand["legal"])])
            stand = schachkern.stand(START, zuege)
        fen = stand["fen"]
        if len(zuege) < 8 or fen in gesehen or stand["schach"] or not stand["legal"]:
            continue
        gesehen.add(fen)
        if abs(schachkern.suche(fen, "qs,order,eval=full", 4)["wert"]) > 150:
            continue
        aus.append(zuege)
    return aus


if __name__ == "__main__":
    ordner, bloecke, threads = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    ordner.mkdir(exist_ok=True)
    for i in range(bloecke):
        ziel = ordner / f"block_{i:02d}.bin"
        if ziel.exists():
            continue
        start = time.time()
        daten = schachkern.daten(VOLL, eroeffnungen(PARTIEN, 20_261_229 + i), KNOTEN, threads)
        ziel.with_suffix(".tmp").write_bytes(daten)
        ziel.with_suffix(".tmp").replace(ziel)
        print(f"Block {i}: {len(daten) // 72} Stellungen in {time.time() - start:.0f} s", flush=True)
    print("fertig", flush=True)
