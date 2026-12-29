"""Diagramm der Lernkurve (Achsen gesperrt)."""

from __future__ import annotations

import plotly.graph_objects as go

NETZ_FARBE = "#1f6fb2"
PROBE_FARBE = "#7fb2e0"
HAND_FARBE = "#c0392b"


def lernkurve(stellungen: list[int], pruef: list[float], probe: list[float], hand: float) -> go.Figure:
    """Fehler über die Zahl der Lernstellungen, dazu die Handbewertung als waagerechte Linie."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stellungen, y=pruef, mode="lines+markers", name="Netz, neue Stellungen", line=dict(color=NETZ_FARBE),
                             marker=dict(size=9), hovertemplate="%{x:,} Stellungen: %{y:.4f}<extra>neue Stellungen</extra>"))
    fig.add_trace(go.Scatter(x=stellungen, y=probe, mode="lines+markers", name="Netz, Lernstellungen",
                             line=dict(color=PROBE_FARBE, dash="dot"), marker=dict(size=8),
                             hovertemplate="%{x:,} Stellungen: %{y:.4f}<extra>Lernstellungen</extra>"))
    fig.add_trace(go.Scatter(x=[stellungen[0], stellungen[-1]], y=[hand, hand], mode="lines", name="Handbewertung, neue Stellungen",
                             line=dict(color=HAND_FARBE, dash="dash"), hovertemplate="%{y:.4f}<extra>Handbewertung</extra>"))
    fig.update_layout(height=300, margin=dict(l=8, r=8, t=8, b=8), separators=",.", legend=dict(orientation="h", y=1.25))
    fig.update_xaxes(title="Lernstellungen (logarithmisch)", type="log", fixedrange=True, tickvals=stellungen,
                     ticktext=[f"{s / 1000:,.0f}".replace(",", ".") + " Tsd." for s in stellungen])
    fig.update_yaxes(title="Mittlerer quadratischer Fehler", fixedrange=True, rangemode="tozero")
    return fig
