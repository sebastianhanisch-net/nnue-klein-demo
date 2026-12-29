"""Kleines Netz: fortschreiben statt neu rechnen - interaktive Konzepte-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Netz 768 → H je Sicht → 1 als Bewertung: welche Eingaben ein Zug ändert, wie viele Additionen das Fortschreiben spart, was das Netz
über Stellungen sagt, wie es gegen die Handbewertung spielt und wie viel das an den Lerndaten hängt. Rechenkern: `schachkern` (Rust).

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import nnk_algorithm as A
import nnk_constants as C
import nnk_evaluation as E
import nnk_netz as N
from nnk_layout import dunkles_design, kopf_css
from nnk_presets import bounds, init_session_state_defaults, load_permalink_settings, sidebar_presets, sync_query_params
from nnk_visualization import lernkurve
from schach_brett import am_zug, brett, lies_fen, notation, variante_text
from schach_pdf import bericht
from schach_wert import wert_text, zahl

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Kleines Netz – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner="Suche …", max_entries=300)
def _zaehlung(stellung, zuege, tiefe, bloecke):
    # Startstellung und gespielte Züge statt der Stellung danach: So zählt die Stellungswiederholung in der Suche mit.
    return A.zaehlung([C.STELLUNGEN[stellung][1]], tiefe, A.netz(bloecke), zuege)


@st.cache_data(show_spinner="Suche …", max_entries=300)
def _enginezug(stellung, zuege, tiefe, bloecke):
    return A.suche(C.STELLUNGEN[stellung][1], tiefe, A.netz(bloecke), False, zuege)["zug"]


def _partien(bloecke):
    return f"{zahl(5000 * bloecke)} Partien"


def _mio(x):
    return E.komma(x / 1e6, 2) if x < 1e8 else E.komma(x / 1e6, 0)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in nnk_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧠 Kleines Netz: fortschreiben statt neu rechnen")
st.markdown(
    """
Ein **neuronales Netz** (hier: zwei Rechenschichten, deren Zahlen aus Beispielpartien gelernt sind) kann die Bewertung von Hand ersetzen.
Eine Suche bewertet aber sehr viele Stellungen. Der Ausweg: Ein Zug ändert nur **wenige Eingaben**, also muss die erste Schicht nicht neu
gerechnet, sondern nur **fortgeschrieben** werden. Ob das Netz besser bewertet als die Handbewertung, ist eine zweite Frage, und sie hängt
an den **Lerndaten**. Gezählt werden hier Rechenschritte, Zeiten sind nicht gemessen. Weiter unten: die Lernkurve, die Partien, die Rechenschritte, **🚧 Grenzen** und die **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/netz-fortschreiben-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Das kleine Netz zählt für jede Figur auf ihrem Feld einen Satz gelernter Zahlen zusammen. Zieht eine Figur, stehen die anderen, wo sie standen: Man zieht nur die Zahlen für das alte Feld ab und addiert die für das neue.

Das spart Rechenschritte, aber nicht immer: Die Suche muss jeden ausprobierten Zug auch wieder zurücknehmen. Stehen nur noch wenige Figuren auf dem Brett, kann neu rechnen billiger sein.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/netz-fortschreiben-erklaert.html)
        """
    )
# erklaerseite:einfach:end


with st.expander("So funktioniert das kleine Netz", expanded=True):
    st.markdown(
        """
1. **Eingaben:** Für jede Kombination aus Figur (6 Arten, eigene oder gegnerische) und Feld (64) gibt es eine Eingabe, zusammen 768. Eingeschaltet
   sind nur die Eingaben der Figuren, die auf dem Brett stehen. Jede Seite schaut aus ihrer eigenen Richtung (zwei **Sichten**).
2. **Erste Schicht:** Je Sicht sind es H Zahlen, der **Akkumulator**. Jede eingeschaltete Eingabe addiert ihre Spalte von H gelernten Gewichten.
3. **Ausgabe:** Beide Akkumulatoren, der der Seite am Zug zuerst, werden auf 0 bis 255 begrenzt, gewichtet und addiert; die Summe, umgerechnet in
   Hundertstelbauern, ist der Wert.
4. **Fortschreiben:** Nach einem Zug werden nur die Spalten der geänderten Eingaben abgezogen und addiert. Gerechnet wird mit ganzen Zahlen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Stellung, Netz und Tiefe wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    stellung = st.selectbox("Stellung", list(C.STELLUNGEN), format_func=lambda k: C.STELLUNGEN[k][0], key="stellung_select")
    bloecke = st.selectbox("Netz gelernt aus", list(C.NETZE), format_func=_partien, key="netz_select",
                           help="So viele Partien der vollen Engine gegen sich selbst hat das Netz als Lernstoff gesehen.")
    tiefe = st.slider("Suchtiefe (Halbzüge)", *bounds("tiefe_slider"), key="tiefe_slider",
                      help="Tiefe der Suche, in der die Rechenschritte gezählt werden. Ein Halbzug ist ein Zug einer Seite.")

sync_query_params({"stellung_select": stellung, "netz_select": int(bloecke), "tiefe_slider": int(tiefe)})
tiefe, bloecke = int(tiefe), int(bloecke)
netz = A.netz(bloecke)

if st.session_state.get("nnk_fuer") != stellung:
    st.session_state["nnk_fuer"] = stellung
    st.session_state["nnk_zuege"] = []
zuege = tuple(st.session_state.setdefault("nnk_zuege", []))

stand = A.stand(stellung, zuege)
fen = stand["fen"]
legal = sorted(stand["legal"])
ende = stand["ende"]


def _ziehen(zug):
    st.session_state["nnk_zuege"] = [*st.session_state["nnk_zuege"], zug]


def _zurueck(alle):
    st.session_state["nnk_zuege"] = [] if alle else st.session_state["nnk_zuege"][:-1]


# --- Brett ---------------------------------------------------------------------------------------------------------------------------------

st.markdown("## ♞ Brett und Zug")
links, rechts = st.columns([3, 2])
zug = None
with rechts:
    st.markdown(f"**Am Zug:** {am_zug(fen)}" + (" · **Schach!**" if stand["schach"] else ""))
    if ende:
        st.info({
            "matt": "**Schachmatt.**",
            "patt": "**Patt** – remis.",
            "50": "**50-Züge-Regel** – remis.",
            "dreifach": "**Dreimal dieselbe Stellung** – remis.",
            "material": "**Zu wenig Material** – remis.",
        }[ende])
    else:
        standard = C.STELLUNGEN[stellung][2]
        if zuege or standard not in legal:
            standard = _enginezug(stellung, zuege, tiefe, bloecke)
        zug = st.selectbox("Welchen Zug untersuchen?", legal, index=legal.index(standard), format_func=lambda z: notation(fen, z),
                           key=f"nnk_zugwahl_{stellung}_{len(zuege)}")
        st.button("Zug ausführen", on_click=_ziehen, args=(zug,), width="stretch", key="nnk_ziehen", type="primary")
    b1, b2 = st.columns(2)
    b1.button("Zug zurück", on_click=_zurueck, args=(False,), disabled=not zuege, width="stretch", key="nnk_zurueck")
    b2.button("Von vorn", on_click=_zurueck, args=(True,), disabled=not zuege, width="stretch", key="nnk_vorn")
    if zuege:
        st.caption("Gespielt: " + " · ".join(variante_text(C.STELLUNGEN[stellung][1], list(zuege))))
with links:
    st.plotly_chart(brett(fen, letzter=zuege[-1] if zuege else None, pfeile=(zug,) if zug else ()), width="stretch", key="nnk_brett",
                    config={"displayModeBar": False})
    st.caption("Pfeil: der untersuchte Zug.")

zeilen_pdf = [f"Stellung: {C.STELLUNGEN[stellung][0]}", f"FEN: {fen}", f"Netz aus {_partien(bloecke)}, H = {netz.h}"]

# --- Eingaben und Fortschreiben ------------------------------------------------------------------------------------------------------------

if zug:
    nach = A.stand(stellung, (*zuege, zug))["fen"]
    aend = N.aenderungen(fen, zug)
    figuren_nachher = len(lies_fen(nach))

    st.markdown(f"## 🔌 Welche Eingaben ändert {notation(fen, zug)}?")
    m1, m2, m3 = st.columns(3)
    m1.metric("Eingaben je Sicht", "768")
    m2.metric("davon eingeschaltet", str(len(lies_fen(fen))))
    m3.metric("durch den Zug geändert", str(len(aend)))
    st.dataframe(
        [{"Schaltet": "aus" if a.vorzeichen < 0 else "an",
          "Figur": f"{'Weiß' if a.figur.isupper() else 'Schwarz'}: {N.ART_NAMEN[a.figur.lower()]} {a.feld}",
          "Nr. Weiß": N.merkmal(a.figur, a.feld, 0), "Nr. Schwarz": N.merkmal(a.figur, a.feld, 1)} for a in aend],
        hide_index=True, width="stretch",
    )
    st.caption("„Nr. Weiß“ und „Nr. Schwarz“: Nummer der Eingabe (0 bis 767) aus Sicht von Weiß und von Schwarz. Schwarz sieht das Brett "
               "gespiegelt, „eigene“ und „fremde“ Figuren vertauscht.")

    st.markdown("## ➕ Fortschreiben oder neu rechnen?")
    acc_vor = netz.akkumulator(fen)
    acc_fort = netz.fortschreiben(acc_vor, fen, zug)
    acc_neu = netz.akkumulator(nach)
    k1, k2, k3 = st.columns(3)
    k1.metric("Additionen: fortschreiben", zahl(N.operationen(len(aend), netz.h)))
    k2.metric("Additionen: neu rechnen", zahl(N.operationen(figuren_nachher, netz.h)))
    k3.metric("Netz: Neuronen je Sicht (H)", str(netz.h))

    st.markdown("**Von Hand: die ersten vier Werte des Akkumulators, Sicht Weiß**")
    spalten = [(a, netz.spalte(N.merkmal(a.figur, a.feld, 0))) for a in aend]
    reihen = []
    for j in range(min(4, netz.h)):
        z = {"Neuron": j + 1, "vorher": acc_vor[0][j]}
        for a, s in spalten:
            z[f"{'−' if a.vorzeichen < 0 else '+'} {N.BUCHSTABEN_DE[a.figur.lower()]}{a.feld}"] = a.vorzeichen * s[j]
        z["nachher"] = acc_fort[0][j]
        z["neu"] = acc_neu[0][j]
        reihen.append(z)
    st.dataframe(reihen, hide_index=True, width="stretch")
    if acc_fort == acc_neu:
        st.success(f"Fortgeschrieben und neu gerechnet ergeben in beiden Sichten dieselben {2 * netz.h} Zahlen. Spalten „nachher“ und „neu“ "
                   "gleichen sich.")
    else:
        st.error("Fortgeschrieben und neu gerechnet weichen ab; das wäre ein Fehler.")
    st.caption("Die Spalten „−“ und „+“ sind die Gewichte, die abgezogen und addiert werden (B Bauer, S Springer, L Läufer, T Turm, D Dame, "
               "K König; dahinter das Feld).")

    st.markdown("## ⚖️ Netzwert neben der Handbewertung")

    def _weiss(wert, f):
        return wert if f.split()[1] == "w" else -wert

    werte = {}
    for spalte, f, titel in zip(st.columns(2), (fen, nach), ("Vor dem Zug", "Nach dem Zug")):
        werte[titel] = (_weiss(A.bewerte_netz(f, netz), f), _weiss(A.bewerte_hand(f), f))
        with spalte:
            st.markdown(f"**{titel}** (Sicht Weiß)")
            a, b = st.columns(2)
            a.metric("Netz", wert_text(werte[titel][0]))
            b.metric("Handbewertung", wert_text(werte[titel][1]))
    art, text = E.verdikt_netzwert(A.bewerte_netz(fen, netz), A.bewerte_hand(fen))
    getattr(st, art)("Vor dem Zug: " + text)
    st.caption("Beide Werte ohne Suche, direkt an der Stellung. Volle Handbewertung: von Hand gesetzte, nicht gelernte Gewichte für Material, "
               "Figur-Feld-Tabellen, Läuferpaar, Bauernstruktur, Türme auf offenen Linien, Beweglichkeit, Bauern vor dem König und Zugrecht.")

    zeilen_pdf += [f"Zug: {notation(fen, zug)}, ändert {len(aend)} Eingaben je Sicht",
                   f"Additionen fortschreiben {zahl(N.operationen(len(aend), netz.h))}, neu rechnen {zahl(N.operationen(figuren_nachher, netz.h))}",
                   f"Netzwert vor dem Zug (Sicht Weiß): {wert_text(werte['Vor dem Zug'][0])}, Handbewertung {wert_text(werte['Vor dem Zug'][1])}"]

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie bleibt das Netz schnell genug?")
if not zug:
    st.info("Am Ende einer Partie gibt es keinen Zug und keine Suche.")
else:
    art, text = E.verdikt_zug(len(aend), figuren_nachher, netz.h)
    getattr(st, art)(text)
    st.markdown(f"**Dasselbe in einer ganzen Suche** ab dieser Stellung, Tiefe {tiefe}, alle Suchtechniken der Reihe, Netz als Bewertung:")
    z = _zaehlung(stellung, zuege, tiefe, bloecke)
    art, text = E.verdikt_suche(z, netz.h)
    getattr(st, art)(text)
    st.caption("Gezählt sind die Additionen in die erste Schicht. „Fortschreiben“ enthält das Zurücknehmen der Züge, bei dem dieselben "
               "Spalten noch einmal gerechnet werden, mit umgekehrtem Vorzeichen. Die Ausgabeschicht rechnet bei jeder Bewertung 2·H "
               "Produkte, gleich auf welche Art.")
    zeilen_pdf += [f"Suche Tiefe {tiefe}: {zahl(z['bewertungen'])} Bewertungen, Additionen fortschreiben "
                   f"{zahl(N.operationen(z['fort_gesamt'], netz.h))}, neu {zahl(N.operationen(z['neu'], netz.h))}"]
    st.download_button(
        "📄 Ergebnis als PDF",
        data=lambda: bericht("Kleines Netz", fen, zeilen_pdf, [], []),
        file_name="kleines_netz.pdf", mime="application/pdf", key="nnk_pdf",
    )

st.markdown("---")

# --- Experimente ---------------------------------------------------------------------------------------------------------------------------

kurve = C.LERNKURVE
stufen = kurve["stufen"]

st.subheader("🔬 Experiment: Reichen die Lerndaten?")
st.caption(f"Lernstoff: Stellungen aus Partien der vollen Engine (alle Suchtechniken der Reihe, volle Handbewertung) gegen sich selbst "
           f"(2.000 Knoten je Zug), Ziel halb Partieergebnis, halb Suchwert. Gemessen auf {zahl(kurve['pruef_stellungen'])} Stellungen aus Partien, die das Netz nie gesehen hat; vorab gerechnet "
           "(tools/lernen.py).")
st.plotly_chart(
    lernkurve([s["stellungen"] for s in stufen], [s["pruef"] for s in stufen], [s["probe"] for s in stufen], kurve["hand"]["pruef"]),
    width="stretch", key="nnk_kurve", config={"displayModeBar": False},
)
st.dataframe(
    [{"Partien": zahl(s["partien"]), "Stellungen": zahl(s["stellungen"]), "Lern": E.fehlertext(s["probe"]), "Neu": E.fehlertext(s["pruef"])}
     for s in stufen]
    + [{"Partien": "Handbewertung", "Stellungen": "–", "Lern": E.fehlertext(kurve["hand"]["probe"]),
        "Neu": E.fehlertext(kurve["hand"]["pruef"])}],
    hide_index=True, width="stretch",
)
st.caption("Fehler: mittlere quadratische Abweichung der erwarteten Punkte (0 bis 1) vom Ziel, kleiner ist besser. „Lern“: auf Stellungen aus "
           "dem Lernstoff. „Neu“: auf Stellungen aus anderen Partien (bis zu rund 3 % davon, meist Endspiele, kommen auch im Lernstoff vor). "
           "Verglichen wird die Bewertung ohne Suche; die Handbewertung ist dafür mit dem Faktor "
           f"{E.komma(kurve['k_hand'])} auf die Skala des Lernziels gebracht.")
art, text = E.verdikt_lernkurve(stufen, kurve["hand"])
getattr(st, art)(text)

st.markdown(f"**Breite der ersten Schicht** bei {zahl(kurve['breiten'][0]['stellungen'])} Lernstellungen:")
st.dataframe(
    [{"H": b["h"], "Datei": f"{b['bytes'] // 1024} KB", "Lern": E.fehlertext(b["probe"]), "Neu": E.fehlertext(b["pruef"]),
      "Je stillem Zug": zahl(N.operationen(2, b["h"]))} for b in kurve["breiten"]],
    hide_index=True, width="stretch",
)
st.caption("„Je stillem Zug“: Additionen beim Fortschreiben, wenn eine Figur zieht und nichts schlägt (ohne Rochade). Ein Lauf je Breite. "
           f"Die App zeigt das Netz mit H = {kurve['h']}.")

st.subheader("🔬 Experiment: Netz gegen Handbewertung am Brett")
duelle = E.lade("partien.json")
st.caption(f"Je Netz 200 Eröffnungen mit getauschten Farben (400 Partien), dieselbe Suche, nur die Bewertung verschieden, "
           f"{zahl(C.PARTIE_KNOTEN)} Knoten je Zug für beide Seiten; vorab gerechnet (tools/messen.py).")
tabelle = []
for d, s in zip(duelle, stufen):
    b = E.bilanz(d["paare"])
    tabelle.append({"Netz aus": _partien(d["bloecke"]), "Elo": f"{b['elo']:+.0f}", "95-%-Bereich": f"{b['von']:+.0f} bis {b['bis']:+.0f}",
                    "S / R / N": f"{b['siege']} / {b['remis']} / {b['niederlagen']}"})
st.dataframe(tabelle, hide_index=True, width="stretch")
art, text = E.verdikt_partien(stufen, duelle)
getattr(st, art)(text)
st.caption("S / R / N: Siege, Remis, Niederlagen der Seite mit Netz. Elo-Unterschied zwischen zwei Einstellungen derselben Engine; bei "
           "fester Knotenzahl zählt nicht, wie lange eine Bewertung dauert. Der 95-%-Bereich erfasst die Streuung über die Eröffnungen, "
           "nicht die zwischen Trainingsläufen.")

st.subheader("🔬 Experiment: Was spart das Fortschreiben in der Suche?")
schritte = E.lade("rechenschritte.json")
st.caption(f"Zwölf feste Stellungen zusammen, Netz mit H = {schritte[0]['h']} aus {_partien(C.NETZ_GROSS)}, alle Suchtechniken der Reihe; "
           "Additionen in die erste Schicht (in Millionen), beim Fortschreiben einschließlich Zurücknehmen.")
st.dataframe(
    [{"Tiefe": z["tiefe"], "Bewertungen": zahl(z["bewertungen"]), "Fortschreiben": _mio(N.operationen(z["fort_gesamt"], z["h"])),
      "Neu": _mio(N.operationen(z["neu"], z["h"])), "Faktor": E.komma(E.faktor_suche(z))} for z in schritte],
    hide_index=True, width="stretch",
)
st.caption("„Faktor“: Additionen neu geteilt durch Additionen fortschreiben. Zug, Wert und Knotenzahl waren in beiden Fällen dieselben. "
           "Zeiten sind nicht gemessen: Gezählt sind Rechenschritte. In Stellungen mit wenigen Figuren kann der Faktor unter 1 liegen.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Grenze | Was passiert | Wer setzt an |
|---|---|---|
| **Wenig Lernstoff** | Das Netz lernt nur aus dem, was in seinen Partien vorkam; die Lernkurve oben zeigt, was die Menge ausmacht | mehr und bessere Partien |
| **Lehrer begrenzt** | Gelernt wird aus Partien und Suchwerten dieser Engine mit Handbewertung | stärkere Lehrer, spätere Lernrunden mit dem Netz |
| **Sehr einfache Eingaben** | Nur Figur auf Feld: nicht nach dem Königsfeld unterschieden, keine Bedrohungen | größere Eingabemengen (siehe Stockfish) |
| **Königszug** | Hier kostet er so viel wie bei jeder anderen Figur (die Rochade schaltet vier Eingaben). Hängen die Eingaben vom Feld des eigenen Königs ab, ändern sich dabei in seiner Sicht sehr viele auf einmal | Preis größerer Eingabemengen |
| **Wenige Figuren** | Neu rechnen kann in der Suche billiger sein als fortschreiben und zurücknehmen | alten Stand aufheben statt zurückrechnen (spart einen Teil) |
| **Rechenzeit nicht gemessen** | Die Partien geben beiden Seiten gleich viele Knoten, nicht gleich viel Zeit | Zeitmessung |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/netz-fortschreiben-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist eine Stellung, gesucht ihr Wert. Die erste Schicht wird als Summe gemerkt und nach einem Zug nur an den geänderten Stellen nachgeführt.

| Symbol | Bedeutung |
|---|---|
| $a^p$ | gemerkte Summen der Sicht p |
| $W_i$ | gelernte Zahlen der Eingabe i |
| $E^-, E^+$ | aus- und eingeschaltete Eingaben |
| $H$ | Zahl der Summen je Sicht |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/netz-fortschreiben-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben** ist eine Stellung mit der Seite am Zug, **gesucht** ihr Wert $v$ in Hundertstelbauern.

| Symbol | Bedeutung |
|---|---|
| $p \in \{\text{eigene Sicht}, \text{Gegnersicht}\}$ | die beiden Sichten, zuerst die der Seite am Zug |
| $x^p \in \{0,1\}^{768}$ | Eingaben der Sicht $p$: 1, wenn die Figur auf dem Feld steht |
| $W \in \mathbb{Z}^{H \times 768}$, $b \in \mathbb{Z}^H$ | Gewichte und Achsenabschnitte der ersten Schicht |
| $o \in \mathbb{Z}^{2H}$, $c \in \mathbb{Z}$ | Gewichte und Achsenabschnitt der Ausgabe |

**Akkumulator** je Sicht: $a^p = b + \sum_{i:\,x^p_i = 1} W_i$, wobei $W_i$ die Spalte der Eingabe $i$ ist.

**Wert** (ganzzahlig, Division zur Null hin abgeschnitten, Grenze ±28.000):
$$v = \operatorname{trunc}\!\left(\frac{400 \cdot \left(c + \sum_{j=1}^{H} \operatorname{clip}(a^{\text{eig}}_j, 0, 255)\, o_j + \sum_{j=1}^{H} \operatorname{clip}(a^{\text{geg}}_j, 0, 255)\, o_{H+j}\right)}{255 \cdot 64}\right)$$

**Fortschreiben** nach einem Zug, mit $E^-$ den ausgeschalteten und $E^+$ den eingeschalteten Eingaben der jeweiligen Sicht:
$$a^p_{\text{neu}} = a^p - \sum_{i \in E^-} W_i + \sum_{i \in E^+} W_i .$$
Die Kosten sind $2H\,(|E^-| + |E^+|)$ Additionen statt $2H \cdot n$ bei $n$ Figuren.

**Lernen:** Die ganzen Zahlen entstehen durch Runden von Gleitkommazahlen, die so angepasst werden, dass $\sigma(v) = 1/(1+10^{-v/400})$
möglichst nah am Ziel $\tfrac12 \cdot \text{Ergebnis} + \tfrac12 \cdot \sigma(\text{Suchwert})$ liegt (mittlerer quadratischer Fehler).

**Stockfish** rechnet ebenfalls in ganzen Zahlen mit Akkumulator-Werten bis 255 und Gewichtsskala 6 Bit (also 64), in einem einzigen Netz mit
Schichten von 1024, 32 und 32 und Eingaben, die Bedrohungen, Bauernpaare und Königsklassen kennen
([nnue_architecture.h](https://github.com/official-stockfish/Stockfish/blob/bdd7e18ed883af61cb429931b0ee4e4a908ec05c/src/nnue/nnue_architecture.h),
[nnue_common.h](https://github.com/official-stockfish/Stockfish/blob/bdd7e18ed883af61cb429931b0ee4e4a908ec05c/src/nnue/nnue_common.h),
[evaluate.h](https://github.com/official-stockfish/Stockfish/blob/bdd7e18ed883af61cb429931b0ee4e4a908ec05c/src/evaluate.h),
Stand 27.12.2026).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
