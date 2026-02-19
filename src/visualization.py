"""
visualization — Gráficos interactivos con Plotly para el análisis A/B.
"""

from __future__ import annotations
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Estilo global ────────────────────────────────────────────────────────────
COLORS: dict[str, str] = {"A": "#4C78A8", "B": "#E45756"}
_TEMPLATE = "plotly_white"
_FONT: dict = dict(family="Inter, Arial, sans-serif", size=13)


def _base_layout(**overrides: object) -> dict:
    """Devuelve un layout Plotly base reutilizable con estética Senior."""
    layout: dict = dict(
        template=_TEMPLATE,
        font=_FONT,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=30, t=80, b=50),
        hovermode="x unified",
        height=450,
    )
    layout.update(overrides)
    return layout


# ── Parte 1 — Priorización ──────────────────────────────────────────────────


def plot_ice_rice_comparison(hypotheses: pd.DataFrame) -> go.Figure:
    """Barras horizontales comparando scores ICE y RICE con estética Seaborn-style."""
    # Ordenamos por RICE para que el flujo de prioridad sea ascendente
    df = hypotheses.copy().sort_values("rice", ascending=True)
    df["label"] = "H" + df.index.astype(str)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("<b>Priorización ICE</b>", "<b>Priorización RICE</b>"),
        shared_yaxes=True,
        horizontal_spacing=0.1,  # Espacio optimizado para evitar solapamientos
    )

    metrics = [
        {"col": "ice", "name": "ICE", "color": COLORS["A"]},
        {"col": "rice", "name": "RICE", "color": COLORS["B"]},
    ]

    for i, m in enumerate(metrics, start=1):
        fig.add_trace(
            go.Bar(
                y=df["label"],
                x=df[m["col"]],
                orientation="h",
                marker_color=m["color"],
                text=df[m["col"]].round(1),
                textposition="outside",
                cliponaxis=False,  # Evita que el texto se corte en los bordes
                customdata=df["hypothesis"],
                hovertemplate="<b>%{y}</b><br>%{customdata}<br>Score: %{x:.1f}<extra></extra>",
            ),
            row=1,
            col=i,
        )

    # Configuración de dimensiones (Relación de aspecto horizontal)
    fig.update_layout(
        **_base_layout(
            title="<b>Contraste Estratégico de Priorización: ICE vs. RICE</b>",
            height=400,  # Menos vertical
            width=1000,  # Más ancho (Estilo 12x4 o 12x5)
            showlegend=False,
            margin=dict(l=100, r=60, t=100, b=60),
        )
    )

    # Activamos la cuadrícula sutil (Grid) y limpiamos ejes
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(200, 200, 200, 0.2)",
        zeroline=False,
        ticksuffix=" ",  # Espaciado extra para etiquetas
    )
    fig.update_yaxes(showgrid=False)  # El eje Y no requiere grid en barras horizontales

    return fig


# ── Parte 2 — Métricas acumuladas ───────────────────────────────────────────


def plot_cumulative_revenue(cumulative: pd.DataFrame) -> go.Figure:
    """Ingreso acumulado por grupo."""
    fig = go.Figure()
    for group, color in COLORS.items():
        data = cumulative[cumulative["group"] == group]
        fig.add_trace(
            go.Scatter(
                x=data["date"],
                y=data["revenue"],
                mode="lines+markers",
                name=f"Grupo {group}",
                line=dict(color=color, width=3),
                marker=dict(size=6),
            )
        )
    fig.update_layout(
        **_base_layout(
            title="Evolución del Ingreso Acumulado",
            yaxis_title="Ingresos ($)",
            yaxis_tickprefix="$",
        )
    )
    return fig


def plot_avg_order_size(cumulative: pd.DataFrame) -> go.Figure:
    """Ticket promedio acumulado por grupo."""
    fig = go.Figure()
    for group, color in COLORS.items():
        data = cumulative[cumulative["group"] == group]
        # Cálculo on-the-fly para evitar redundancia en el DF
        avg_order = data["revenue"] / data["orders"].replace(0, 1)
        fig.add_trace(
            go.Scatter(
                x=data["date"],
                y=avg_order,
                mode="lines",
                name=f"Grupo {group}",
                line=dict(color=color, width=3),
            )
        )
    fig.update_layout(
        **_base_layout(
            title="Ticket Promedio Acumulado (Average Order Value)",
            yaxis_title="Monto Promedio ($)",
            yaxis_tickprefix="$",
        )
    )
    return fig


# ── Anomalías y Dispersión ──────────────────────────────────────────────────


def plot_orders_per_user(orders: pd.DataFrame) -> go.Figure:
    """Dispersión del número de pedidos por usuario (Detección de outliers)."""
    orders_by_user = (
        orders.groupby("visitor_id", observed=True)["transaction_id"]
        .nunique()
        .reset_index()
        .sort_values("transaction_id", ascending=False)
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(len(orders_by_user))),
            y=orders_by_user["transaction_id"],
            mode="markers",
            marker=dict(
                color=COLORS["A"],
                size=7,
                opacity=0.6,
                line=dict(width=1, color="white"),
            ),
            name="Pedidos / Usuario",
        )
    )
    fig.update_layout(
        **_base_layout(
            title="Distribución de Frecuencia de Compra por Usuario",
            xaxis_title="Usuarios (Indexados)",
            yaxis_title="Nº de Pedidos",
        )
    )
    return fig


def plot_revenue_distribution(orders: pd.DataFrame, ylim: float = 2000) -> go.Figure:
    """Dispersión del monto de ingresos por pedido (Detección de outliers)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(len(orders))),
            y=orders["revenue"],
            mode="markers",
            marker=dict(
                color=COLORS["B"],
                size=7,
                opacity=0.6,
                line=dict(width=1, color="white"),
            ),
            name="Ingresos / Pedido",
        )
    )
    fig.update_layout(
        **_base_layout(
            title="Distribución de Ingresos por Pedido",
            xaxis_title="Pedidos (Indexados)",
            yaxis_title="Ingreso ($)",
            yaxis_range=[0, ylim],
        )
    )
    return fig


def plot_relative_difference(cumulative: pd.DataFrame) -> go.Figure:
    """Gráfico de diferencia relativa en ticket promedio acumulado."""
    # Filtrado y merge
    cumulative_a = cumulative[cumulative["group"] == "A"][["date", "revenue", "orders"]]
    cumulative_b = cumulative[cumulative["group"] == "B"][["date", "revenue", "orders"]]
    merged = cumulative_a.merge(cumulative_b, on="date", suffixes=["_A", "_B"])

    # Cálculo de métricas
    merged["avg_order_A"] = merged["revenue_A"] / merged["orders_A"]
    merged["avg_order_B"] = merged["revenue_B"] / merged["orders_B"]
    merged["rel_diff"] = (merged["avg_order_B"] / merged["avg_order_A"]) - 1

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=merged["date"],
            y=merged["rel_diff"],
            mode="lines",
            name="Diferencia Relativa (B/A - 1)",
            line=dict(color="#2ca02c"),
        )
    )
    # Línea base (0%)
    fig.add_hline(y=0, line_dash="dash", line_color="gray")

    fig.update_layout(
        **_base_layout(
            title="Diferencia Relativa en Ticket Promedio Acumulado (Grupo B vs A)",
            yaxis_title="Cambio Relativo",
            yaxis_tickformat=".0%",
        )
    )
    return fig


def plot_conversion_rate(cumulative: pd.DataFrame) -> go.Figure:
    """Gráfico de tasa de conversión acumulada por grupo."""
    fig = go.Figure()
    for group, color in COLORS.items():
        data = cumulative[cumulative["group"] == group]
        # Cálculo on-the-fly
        conversion = data["orders"] / data["visits"]

        fig.add_trace(
            go.Scatter(
                x=data["date"],
                y=conversion,
                mode="lines",
                name=f"Grupo {group}",
                line=dict(color=color, width=3),
            )
        )

    fig.update_layout(
        **_base_layout(
            title="Tasa de Conversión Acumulada",
            yaxis_title="Conversión",
            yaxis_tickformat=".2%",
        )
    )
    return fig
