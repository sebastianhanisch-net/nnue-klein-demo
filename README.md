# Kleines Netz: fortschreiben statt neu rechnen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-nnue-klein-demo.streamlit.app/)**

Teil der Reihe **Schachengine** („Konzepte“) für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Reihe baut eine
kleine Engine Schritt für Schritt auf. Hier ersetzt ein kleines neuronales Netz die Bewertung von Hand.

## Warum dieses Problem

Eine Suche bewertet sehr viele Stellungen. Die erste Schicht eines Netzes neu zu rechnen, kostet bei jeder Stellung für jede Figur auf dem Brett eine
Addition je Neuron und Sicht. **Kernfrage:** Wie bleibt ein Netz trotzdem schnell genug für die Suche? Und die zweite Frage: Bewertet es besser als
die Bewertung von Hand? Zur ersten Frage werden hier Rechenschritte gezählt, keine Zeiten gemessen.

## Modell

Ein **neuronales Netz** ist hier eine Folge von zwei Rechenschichten, deren Zahlen aus Beispielpartien gelernt werden.

- **Eingaben:** Figur (6 Arten, eigene oder gegnerische) auf Feld (64), zusammen 768 je **Sicht** (die Sicht von Weiß und die von Schwarz); eingeschaltet
  sind nur die der Figuren auf dem Brett.
- **Erste Schicht (Akkumulator):** je Sicht H Zahlen; jede eingeschaltete Eingabe addiert ihre Spalte von H Gewichten.
- **Ausgabe:** beide Akkumulatoren (Seite am Zug zuerst), auf 0 bis 255 begrenzt, gewichtet summiert.
- **Fortschreiben:** Ein Zug ändert zwei bis vier Eingaben; nur ihre Spalten werden addiert oder abgezogen. Alles in ganzen Zahlen.

Einzelheiten im Expander „📐 Mathematische Formulierung“.

## Methodik

- **Rechenkern** `schachkern` in Rust, derselbe wie in den anderen Demos der Reihe; die Suche ist bei Netz und Handbewertung gleich. Sie nutzt
  Ruhesuche, Zugsortierung, Stellungstabelle, Nullfenster, Aspirationsfenster, Null-Zug, das Kürzen später Züge, Schachverlängerung, Beschneiden und
  Abtauschprüfung („alle Suchtechniken der Reihe“).
- **Volle Handbewertung:** alle Merkmale der Bewertung von Hand im Rechenkern, mit von Hand gesetzten, nicht gelernten Gewichten: Material,
  Figur-Feld-Tabellen, Läuferpaar, doppelte, vereinzelte und freie Bauern, Türme auf offenen und halboffenen Linien, Beweglichkeit, Bauern vor dem
  König, Zugrecht. **Volle Engine** heißt: alle Suchtechniken der Reihe mit dieser Bewertung.
- **Lerndaten:** Partien der vollen Engine gegen sich selbst (je Block 5.000 Partien, 2.000 Knoten je Zug, nach acht zufälligen Halbzügen), aufgehoben
  wird rund die Hälfte der ruhigen Stellungen (kein Schach, der gespielte Zug weder Schlag noch Umwandlung, kein Matt in Sicht). Ziel je Stellung:
  halb das Partieergebnis, halb der Suchwert (in erwartete Punkte umgerechnet).
  Block 0 ist nie Lernstoff: Aus ihm kommen die Entwicklungsmenge (wann das Training endet) und, aus anderen Partien, die Prüfmenge (nur zum Messen).
- **Training** in NumPy/SciPy (`tools/lernen.py`): Verfahren Adam, Lernrate halbiert, wenn der Fehler auf der Entwicklungsmenge zwei Durchgänge lang
  nicht gesunken ist, Gewichtszerfall gegen das Auswendiglernen, jede Stellung zufällig auch links-rechts gespiegelt; danach Runden auf ganze Zahlen.
- **Vergleich mit der Handbewertung:** Damit der Fehlervergleich nicht an der Skala hängt, bekommt die Handbewertung den Umrechnungsfaktor
  K = 0,9, mit dem sie das Lernziel auf den Lernstellungen am besten trifft. Verglichen wird die Bewertung der Stellung selbst, ohne Suche.
- **Zweite Rechenwege:** das Netz in NumPy/SciPy und in reinem Python (`nnk_netz.py`) in denselben ganzen Zahlen, nur für App und Tests.

## Befunde (gemessen, keine Behauptungen)

**Von Hand:** Nach Sg1–f3 in der Startstellung geht je Sicht eine Eingabe aus und eine an. Bei H = 64 sind das 256 statt 4.096 Additionen für die erste
Schicht (beide Sichten zusammen); die Ausgabeschicht wird in beiden Fällen neu gerechnet.

**Was spart das Fortschreiben in einer Suche?** Zwölf feste Stellungen zusammen, Netz mit H = 64 aus 45.000 Partien, alle Suchtechniken der Reihe.
Additionen in die erste Schicht, beim Fortschreiben einschließlich des Zurücknehmens der Züge:

| Tiefe | Bewertungen | fortschreiben | neu rechnen | Faktor |
|---|---|---|---|---|
| 1 | 952 | 1.079.808 | 3.585.024 | 3,3 |
| 2 | 2.803 | 3.676.160 | 10.411.520 | 2,8 |
| 3 | 6.789 | 11.172.096 | 24.986.752 | 2,2 |
| 4 | 12.112 | 20.522.752 | 44.381.312 | 2,2 |

In der ganzen Suche spart das Fortschreiben weit weniger als beim einzelnen stillen Zug: Die Suche schreibt bei jedem ausprobierten Zug fort und nimmt ihn wieder zurück, bewertet aber nicht jede dieser Stellungen; neu gerechnet wird nur dort, wo bewertet wird. Zug, Wert und Knotenzahl sind in beiden Fällen dieselben.

**Bei wenigen Figuren kann es sich in der Suche nicht lohnen.** Dieselbe Zählung je Stellung der App (sieben Stellungen, Tiefe 1 bis 4, also 28 Fälle): In den fünf Stellungen mit fast vollem Brett liegt der Faktor zwischen 2,0 und 7,0. Im Turmendspiel liegt er bei Tiefe 1 bei 1,1 und bei Tiefe 2 bis 4 unter 1 (0,7 bis 0,8), in der Umwandlungs-Stellung mit vier Figuren in allen vier Tiefen darunter (0,3 bis 0,6). Dort ist neu rechnen billiger als fortschreiben und zurücknehmen.

**Reichen die Lerndaten?** Fehler als mittlere quadratische Abweichung der erwarteten Punkte (0 bis 1) vom Lernziel, kleiner ist besser. „Lern“:
21.215 Stellungen aus dem Lernstoff (jede zehnte aus dem ersten Lernblock); „neu“: 21.477 Stellungen aus Partien, die keines der Netze gesehen hat.
Einzelne dieser Stellungen kommen trotzdem auch im Lernstoff vor, fast nur Endspiele mit höchstens sieben Figuren (beim größten Netz 669, rund 3 %;
Nachrechnung mit den Lerndaten, nicht im Test). Ohne sie gerechnet liegt bei jeder Datenmenge dieselbe Seite vorn (Netz oder Handbewertung).

| Partien | Stellungen | Lern | neu |
|---|---|---|---|
| 5.000 | 212.141 | 0,0260 | 0,0325 |
| 10.000 | 424.660 | 0,0262 | 0,0311 |
| 20.000 | 848.974 | 0,0258 | 0,0301 |
| 45.000 | 1.911.990 | 0,0265 | 0,0293 |
| Handbewertung | – | 0,0304 | 0,0307 |

Mit jedem Schritt sinkt der Fehler auf neuen Stellungen, die Abnahme wird kleiner (5.000 → 10.000 Partien: −4,1 %, 10.000 → 20.000: −3,3 %, 20.000 → 45.000: −2,5 %). Am letzten Schritt sank er also noch; mehr Lerndaten wurden nicht gerechnet. Auf neuen Stellungen liegt der Fehler des Netzes mit 5.000 und 10.000 Partien über dem der Handbewertung, mit 20.000 und 45.000 darunter. Auf Lernstellungen liegt er schon mit 5.000 Partien rund ein Fünftel unter dem auf neuen: Das Netz passt sich an Einzelheiten der Lernpartien an, die anderswo nicht gelten. Die Lernstellungen allein würden also täuschen.

**Breite der ersten Schicht** bei 1.911.990 Lernstellungen:

| H | Datei | Lern | neu | Additionen je stillem Zug |
|---|---|---|---|---|
| 16 | 24 KB | 0,0285 | 0,0294 | 64 |
| 64 | 96 KB | 0,0265 | 0,0293 | 256 |
| 128 | 192 KB | 0,0258 | 0,0294 | 512 |

Auf neuen Stellungen liegen die drei Breiten hier praktisch gleichauf (Unterschied unter 0,5 %); auf Lernstellungen wird das breitere Netz besser. Bei dieser Datenmenge bringen mehr Neuronen also auf den Lernpartien etwas, auf neuen Stellungen zeigt sich das nicht (ein Lauf je Breite). Ob sich das mit mehr Daten ändert, ist nicht gemessen. Am Brett wurde nur H = 64 gespielt.

**Am Brett:** je Netz 200 Eröffnungen mit getauschten Farben (400 Partien), 8.000 Knoten je Zug für beide Seiten, dieselbe Suche, nur die Bewertung
verschieden. Elo-Unterschied aus Sicht des Netzes gegenüber der vollen Handbewertung, mit 95-%-Bereich (er erfasst die Streuung über die Eröffnungen,
nicht die zwischen Trainingsläufen):

| Netz aus Partien | Siege / Remis / Niederlagen | Elo |
|---|---|---|
| 5.000 | 101 / 65 / 234 | -120 (-154 bis -88) |
| 10.000 | 140 / 73 / 187 | -41 (-70 bis -12) |
| 20.000 | 181 / 62 / 157 | +21 (-10 bis +52) |
| 45.000 | 191 / 76 / 133 | +51 (+21 bis +81) |

Mit 5.000 und 10.000 Partien Lernstoff verliert das Netz gegen die Handbewertung, mit 20.000 ist kein Unterschied nachweisbar, mit 45.000 gewinnt es: Der ganze Bereich liegt über null. Das gilt bei gleicher Knotenzahl, nicht bei gleicher Zeit.

Die Lerndaten erzeugt `python tools/erzeugen.py daten 9 4` (sie liegen wegen ihrer Größe nicht im Repo; mit einem anderen Stand des
Rechenkerns können einzelne Partien anders verlaufen), Netze und Lernkurve daraus `python tools/lernen.py`, Partien und Rechenschritte
`python tools/messen.py`. `tests/test_claims.py` rechnet die Zahlen der Tabellen nach; von den Partien spielt er je Netz vier Eröffnungen neu.

## Ehrliche Grenzen

- **Gleiche Knotenzahl, nicht gleiche Zeit.** Die Partien geben beiden Seiten 8.000 Knoten je Zug. Wie teuer eine Netzbewertung neben der
  Handbewertung ist, ist nicht gemessen; bei gleicher Bedenkzeit kann das Ergebnis anders ausfallen.
- **Gegner und Lehrer sind dieselbe Engine.** Gemessen wird gegen ihre Handbewertung, nicht gegen andere Programme; der Lernstoff stammt aus ihren
  Partien mit dieser Handbewertung (2.000 Knoten je Zug).
- **Datenmenge.** Gemessen ist bis 45.000 Partien; am letzten Schritt sank der Fehler noch.
- **Ein Lauf je Netz.** Jede Datenmenge und jede Breite wurde einmal trainiert (ein Zufalls-Seed); wie stark Läufe streuen, ist nicht gemessen.
  Kleine Unterschiede zwischen Fehlerwerten oder Elo-Zahlen sagen deshalb wenig.
- **Rechenschritte.** Gezählt sind nur die Additionen in die erste Schicht; die Ausgabeschicht rechnet in beiden Fällen gleich. Der Rechenkern
  nimmt einen Zug zurück, indem er die Spalten wieder abzieht und addiert; ein Programm, das stattdessen den alten Stand aufhebt, spart diese
  Additionen. Andere Stellungen, Tiefen, Netze oder Suchtechniken geben andere Faktoren.

## Verifikation

- **Orakel:** Die Netzwerte des Rechenkerns stimmen mit der eigenen Rechnung in NumPy/SciPy in ganzen Zahlen überein, in Stichproben auch mit der in
  reinem Python (an festen und zufällig erspielten Stellungen, mit den vier Netzen der Lernkurve und zwei Zufallsnetzen, die Begrenzung und
  Abschneiden ausreizen; `tests/test_oracle_nnue.py`).
- **Fortschreiben:** Über alle Zugfolgen bis Tiefe 2 aus vier Teststellungen (aus der Startstellung bis Tiefe 3) weicht der fortgeschriebene
  Akkumulator nirgends vom neu gerechneten ab (geprüft mit dem größten Netz und einem Zufallsnetz). An festen Teststellungen liefert die Suche mit
  Neurechnen denselben Zug, Wert, dieselbe Knotenzahl und Variante.
- **Training:** An einem kleinen Beispiel stimmt der Gradient mit Differenzenquotienten überein (`tests/test_lernen.py`).
- **Fehlerwerte und Partien:** Die Fehler werden aus den Netzdateien und den gespeicherten Stellungen neu gerechnet; von den Partien wird ein Teil neu
  gespielt und muss dieselben Ergebnisse liefern. Die Netze selbst entstehen aus Lerndaten, die wegen ihrer Größe nicht im Repo liegen.
- **Oberfläche:** AppTest für jede Stellung, jedes Preset, jedes Netz, jeden Knopf und den Permalink.

## Quellen

- [Stockfish, nnue_architecture.h](https://github.com/official-stockfish/Stockfish/blob/bdd7e18ed883af61cb429931b0ee4e4a908ec05c/src/nnue/nnue_architecture.h)
  und [nnue_common.h](https://github.com/official-stockfish/Stockfish/blob/bdd7e18ed883af61cb429931b0ee4e4a908ec05c/src/nnue/nnue_common.h) (Stand
  27.12.2026), dazu [evaluate.h](https://github.com/official-stockfish/Stockfish/blob/bdd7e18ed883af61cb429931b0ee4e4a908ec05c/src/evaluate.h): ein
  einziges Netz mit Schichten 1024, 32, 32 und Eingaben für Bedrohungen, Bauernpaare und Königsklassen; ganze Zahlen mit Akkumulator-Obergrenze 255
  und Gewichtsskala 6 Bit.
- Schachfiguren: Satz „cburnett“ von Colin M.L. Burnett, der Standard auf Lichess, genutzt unter BSD-Lizenz
  ([figuren/LICENSE.txt](figuren/LICENSE.txt)).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `nnk_algorithm.py` | Anbindung an den Rechenkern, Zählung der Rechenschritte |
| `nnk_netz.py` | Netzdatei, Eingaben, erste Schicht in reinem Python |
| `nnk_constants.py` | Stellungen, Regler, Presets, Sucheinstellungen |
| `nnk_evaluation.py` | Verdikte, Elo-Rechnung, Messreihen lesen |
| `nnk_presets.py`, `nnk_layout.py`, `nnk_visualization.py` | Permalink und Presets, fester Kopf, Diagramm |
| `schach_brett.py`, `schach_pdf.py`, `schach_wert.py` | Brett, Zugschreibweise, PDF, Werte als Text |
| `tools/lernen.py`, `tools/messen.py` | Training, Partien, Rechenschritte |
| `messung/` | Netze, Lernkurve, Partien, Rechenschritte, Prüf- und Probestellungen |
| `figuren/` | die zwölf Figuren als SVG, mit Lizenz |
| `modul_frisch.py` | lädt geänderte Hilfsmodule in der Cloud neu |
| `tests/` | Tests, darin `schach_ref.py` als eigene Regel-Referenz |

## Bewusst nicht umgesetzt

Eingaben, die vom Königsfeld oder von Bedrohungen abhängen, weitere Schichten, Lernrunden mit Partien des Netzes selbst und Zeitmessungen.

## Lokal ausführen

Der Rechenkern kommt unter Linux (x86_64) als fertiges Wheel aus `requirements.txt`. Unter Windows und macOS vorher aus den Quellen des Kerns bauen
(Rust und maturin nötig).

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und Rust; trainiert mit NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
