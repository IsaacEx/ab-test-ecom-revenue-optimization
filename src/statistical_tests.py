"""
statistical_tests — Métricas acumuladas, detección de anomalías y
pruebas de significancia para el análisis A/B.
"""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy import stats

try:
    from statsmodels.stats.power import TTestIndPower

    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


# ── Métricas acumuladas ──────────────────────────────────────────────────────


def build_cumulative_data(
    orders: pd.DataFrame,
    visits: pd.DataFrame,
) -> pd.DataFrame:
    """Construye métricas acumuladas por día y grupo (vectorizado).

    Columnas resultantes: date, group, orders, buyers, revenue, visits.
    Usa el rango de fechas completo de *visits* como base.
    """
    # Pedidos diarios por grupo
    daily_orders = (
        orders.groupby(["date", "group"], observed=True)
        .agg(
            daily_orders=("transaction_id", "nunique"),
            daily_revenue=("revenue", "sum"),
        )
        .reset_index()
    )

    # Nuevos compradores por día (fecha de primera compra)
    first_purchase = (
        orders.groupby(["group", "visitor_id"], observed=True)["date"]
        .min()
        .reset_index()
    )
    daily_new_buyers = (
        first_purchase.groupby(["date", "group"], observed=True)
        .size()
        .reset_index(name="daily_buyers")
    )

    # Base: todas las fechas de visits (cobertura completa del experimento)
    base = visits[["date", "group", "visits"]].copy()

    result = (
        base.merge(daily_orders, on=["date", "group"], how="left")
        .merge(daily_new_buyers, on=["date", "group"], how="left")
        .fillna({"daily_orders": 0, "daily_revenue": 0.0, "daily_buyers": 0})
        .sort_values(["group", "date"])
    )

    # Acumulados por grupo
    for daily_col, cum_col in [
        ("daily_orders", "orders"),
        ("daily_revenue", "revenue"),
        ("daily_buyers", "buyers"),
        ("visits", "visits"),
    ]:
        result[cum_col] = result.groupby("group", observed=True)[daily_col].cumsum()

    return result[
        ["date", "group", "orders", "buyers", "revenue", "visits"]
    ].reset_index(drop=True)


# ── Detección de anomalías ───────────────────────────────────────────────────


def compute_percentiles(
    series: pd.Series,
    percentiles: list[int] | None = None,
) -> dict[int, float]:
    """Calcula percentiles de una serie numérica."""
    if percentiles is None:
        percentiles = [95, 99]
    values = np.percentile(np.array(series, dtype=float), percentiles)
    return {p: round(float(v), 1) for p, v in zip(percentiles, values)}


def detect_anomalous_users(
    orders: pd.DataFrame,
    order_threshold: int = 2,
    revenue_threshold: float = 415.0,
) -> pd.Series:
    """Identifica usuarios anómalos por volumen de pedidos o monto atípico.

    Parameters
    ----------
    order_threshold : int
        Usuarios con *más* de este número de pedidos se marcan como anómalos.
    revenue_threshold : float
        Pedidos con revenue superior marcan al usuario como anómalo.
    """
    orders_per_user = (
        orders.groupby("visitor_id", observed=True)["transaction_id"]
        .nunique()
        .reset_index(name="n_orders")
    )
    high_freq = orders_per_user.loc[
        orders_per_user["n_orders"] > order_threshold, "visitor_id"
    ]
    high_rev = orders.loc[orders["revenue"] > revenue_threshold, "visitor_id"]

    return (
        pd.concat([high_freq, high_rev])
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )


# ── Preparación de muestras ─────────────────────────────────────────────────


def prepare_conversion_samples(
    orders: pd.DataFrame,
    visits: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Construye muestras de conversión (pedidos/visitante) por grupo.

    Para cada grupo: compradores (n pedidos) + no-compradores (0).
    El tamaño total de la muestra equivale a la suma de visitas del grupo.
    """
    samples: dict[str, pd.Series] = {}
    for group in ("A", "B"):
        buyer_orders = (
            orders[orders["group"] == group]
            .groupby("visitor_id", observed=True)["transaction_id"]
            .nunique()
        )
        total_visitors = int(visits.loc[visits["group"] == group, "visits"].sum())
        n_non_buyers = total_visitors - len(buyer_orders)
        non_buyers = pd.Series(np.zeros(max(n_non_buyers, 0)), name="orders")
        samples[group] = pd.concat(
            [buyer_orders.reset_index(drop=True), non_buyers],
            ignore_index=True,
        )
    return samples["A"], samples["B"]


# ── Tests estadísticos ──────────────────────────────────────────────────────


@dataclass
class TestResult:
    """Resultado de un test Mann-Whitney U."""

    metric: str
    variant: str
    p_value: float
    is_significant: bool
    relative_diff: float
    mean_a: float
    mean_b: float
    alpha: float = 0.05
    # Métricas adicionales de precisión
    cohens_d: float | None = None
    power: float | None = None
    conf_interval: tuple[float, float] | None = None

    def summary(self) -> str:
        """Resumen formateado del resultado."""
        sig = "SÍ" if self.is_significant else "NO"

        # Formateo condicional de métricas opcionales
        d_str = f"{self.cohens_d:.4f}" if self.cohens_d is not None else "N/A"
        pow_str = f"{self.power:.4f}" if self.power is not None else "N/A"
        ci_str = (
            f"[{self.conf_interval[0]:.4f}, {self.conf_interval[1]:.4f}]"
            if self.conf_interval
            else "N/A"
        )

        return (
            f"  p-valor       : {self.p_value:.4f}\n"
            f"  Significativo : {sig} (α = {self.alpha})\n"
            f"  Media A       : {self.mean_a:.4f}\n"
            f"  Media B       : {self.mean_b:.4f}\n"
            f"  Δ relativa    : {self.relative_diff:+.2%}\n"
            f"  IC (95%)      : {ci_str}\n"
            f"  Cohen's d     : {d_str}\n"
            f"  Potencia (1-β): {pow_str}"
        )


def _compute_cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Calcula el tamaño del efecto Cohen's d para dos muestras independientes."""
    nx = len(x)
    ny = len(y)
    dof = nx + ny - 2
    if dof <= 0:
        return 0.0

    vx = np.var(x, ddof=1)
    vy = np.var(y, ddof=1)

    pooled_std = math.sqrt(((nx - 1) * vx + (ny - 1) * vy) / dof)
    if pooled_std == 0:
        return 0.0

    return (np.mean(y) - np.mean(x)) / pooled_std


def _compute_power(
    effect_size: float, nobs1: int, ratio: float, alpha: float
) -> float | None:
    """Calcula la potencia estadística (post-hoc) usando statsmodels."""
    if not HAS_STATSMODELS or effect_size == 0:
        return None

    try:
        power_analysis = TTestIndPower()
        power = power_analysis.solve_power(
            effect_size=effect_size, nobs1=nobs1, ratio=ratio, alpha=alpha, power=None
        )
        return float(power)
    except Exception:
        return None


def _compute_confidence_interval(
    x: np.ndarray, y: np.ndarray, alpha: float = 0.05
) -> tuple[float, float]:
    """Calcula el intervalo de confianza (aprox. t-test) para la diferencia de medias."""
    # Nota: Mann-Whitney es sobre rangos, pero el IC suele interesarle al negocio
    # sobre la diferencia real de métricas (conversión/dinero).
    # Usamos Welch's t-interval como aproximación robusta para la diferencia.

    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)

    mean_diff = np.mean(y) - np.mean(x)

    # Error estándar de la diferencia
    se_diff = math.sqrt(vx / nx + vy / ny)

    # Grados de libertad (Welch-Satterthwaite)
    dof_num = (vx / nx + vy / ny) ** 2
    dof_den = (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    dof = dof_num / dof_den if dof_den > 0 else (nx + ny - 2)

    t_crit = stats.t.ppf(1 - alpha / 2, df=dof)
    margin = t_crit * se_diff

    return (mean_diff - margin, mean_diff + margin)


def mannwhitney_test(
    sample_a: pd.Series,
    sample_b: pd.Series,
    metric: str = "",
    variant: str = "bruto",
    alpha: float = 0.05,
) -> TestResult:
    """Ejecuta Mann-Whitney U y devuelve un TestResult extendido."""
    x = np.array(sample_a, dtype=float)
    y = np.array(sample_b, dtype=float)

    # Test principal (no paramétrico)
    _, p_value = stats.mannwhitneyu(x, y, alternative="two-sided")

    mean_a = float(np.mean(x))
    mean_b = float(np.mean(y))
    rel_diff = (mean_b / mean_a - 1) if mean_a != 0 else float("inf")

    # Métricas adicionales de precisión
    cohens_d = _compute_cohens_d(x, y)

    nobs1 = len(x)
    nobs2 = len(y)
    ratio = nobs2 / nobs1 if nobs1 > 0 else 0
    power = _compute_power(cohens_d, nobs1, ratio, alpha) if nobs1 > 0 else None

    # IC para la diferencia de medias (útil para negocio)
    # Ajustamos alpha si es necesario (el usuario pasa 0.025 para test,
    # pero el IC se suele reportar al 95% estándar o consistente con alpha).
    # Usaremos 0.05 estándar si alpha < 0.05 para reportar "IC 95%", o consistente si se prefiere.
    # El usuario pidió "Intervalos de confianza (CI): Reportar el rango de incertidumbre".
    # Usaremos el alpha del test para consistencia estricta (ej. 97.5%) o 0.05 para 95%.
    # Dado que summary dice "IC (95%)", usaremos alpha=0.05 fijo para el IC
    # salvo que se quiera estricto. El usuario dijo "alpha de 0.05 por defecto" en reglas globles.
    ic_alpha = 0.05
    conf_interval = _compute_confidence_interval(x, y, alpha=ic_alpha)

    return TestResult(
        metric=metric,
        variant=variant,
        p_value=float(p_value),
        is_significant=p_value < alpha,
        relative_diff=rel_diff,
        mean_a=mean_a,
        mean_b=mean_b,
        alpha=alpha,
        cohens_d=cohens_d,
        power=power,
        conf_interval=conf_interval,
    )


def run_filtered_test(
    orders: pd.DataFrame,
    visits: pd.DataFrame | None,
    metric_type: str,
    filter_by: str,
    percentile: int,
    alpha: float = 0.05,
) -> TestResult:
    """Ejecuta una prueba Mann-Whitney filtrando outliers automáticamente.

    Encapsula la lógica de cálculo de percentiles, filtrado y ejecución del test
    para mantener el notebook limpio.
    """
    # 1. Calcular umbral y filtrar
    if filter_by == "frequency":
        # Filtro por frecuencia de pedidos (para Conversion Rate)
        orders_per_user = orders.groupby("visitor_id", observed=True)[
            "transaction_id"
        ].nunique()
        limit = float(np.percentile(orders_per_user, percentile))
        anomalous = detect_anomalous_users(
            orders, order_threshold=int(limit), revenue_threshold=float("inf")
        )
        variant_label = f"Filtro P{percentile} Frecuencia"
        limit_str = f"{int(limit)} pedidos"

    elif filter_by == "monetary":
        # Filtro por monto de revenue (para AOV)
        limit = float(np.percentile(orders["revenue"], percentile))
        anomalous = detect_anomalous_users(
            orders, order_threshold=float("inf"), revenue_threshold=limit
        )
        variant_label = f"Filtro P{percentile} Monto"
        limit_str = f"${limit:.2f}"
    else:
        raise ValueError("filter_by debe ser 'frequency' o 'monetary'")

    orders_filtered = orders[~orders["visitor_id"].isin(anomalous)]

    print(f"Umbral {filter_by} (P{percentile}): > {limit_str}")
    print(f"Usuarios anómalos eliminados: {len(anomalous)}")

    # 2. Preparar muestras y ejecutar test
    if metric_type == "conversion":
        if visits is None:
            raise ValueError("Se requiere dataframe 'visits' para conversión")
        sample_a, sample_b = prepare_conversion_samples(orders_filtered, visits)
        metric_label = "Tasa de Conversión"
        print(f"--- {metric_label} ({variant_label}) ---")

    elif metric_type == "aov":
        sample_a = orders_filtered.loc[orders_filtered["group"] == "A", "revenue"]
        sample_b = orders_filtered.loc[orders_filtered["group"] == "B", "revenue"]
        metric_label = "Ticket Promedio"
        print(f"--- {metric_label} ({variant_label}) ---")

    else:
        raise ValueError("metric_type debe ser 'conversion' o 'aov'")

    return mannwhitney_test(
        sample_a, sample_b, metric=metric_label, variant=variant_label, alpha=alpha
    )
