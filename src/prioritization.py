"""
prioritization — Frameworks ICE y RICE para priorización de hipótesis.
"""

import pandas as pd


def calculate_ice(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula el score ICE = (impact * confidence) / effort.
    Devuelve el DataFrame ordenado de mayor a menor ICE.
    """
    result = df.copy()
    # Aseguramos float para el cálculo preciso
    impact = result["impact"].astype(float)
    confidence = result["confidence"].astype(float)
    effort = result["effort"].astype(float)

    result["ice"] = ((impact * confidence) / effort).round(2)

    return result.sort_values("ice", ascending=False)


def calculate_rice(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula el score RICE = (reach * impact * confidence) / effort.
    Ordena por RICE descendente.
    """
    result = df.copy()
    reach = result["reach"].astype(float)
    impact = result["impact"].astype(float)
    confidence = result["confidence"].astype(float)
    effort = result["effort"].astype(float).replace(0, 0.1)

    # Calculamos ICE internamente si no existe para la comparativa posterior
    if "ice" not in result.columns:
        result["ice"] = ((impact * confidence) / effort).round(2)

    result["rice"] = ((reach * impact * confidence) / effort).round(2)

    return result.sort_values("rice", ascending=False)


def rank_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera una tabla comparativa de rankings ICE y RICE con delta de posición.
    """
    # Calculamos ambos scores
    if "ice" not in df.columns or "rice" not in df.columns:
        df_prioritized = calculate_rice(df)
    else:
        df_prioritized = df

    comp = df_prioritized.copy()

    # Calculamos rankings (1 es el mejor)
    comp["rank_ice"] = comp["ice"].rank(ascending=False, method="min").astype(int)
    comp["rank_rice"] = comp["rice"].rank(ascending=False, method="min").astype(int)

    # Delta: Un valor positivo indica que subió en prioridad al usar RICE
    comp["rank_delta"] = comp["rank_ice"] - comp["rank_rice"]

    cols = ["hypothesis", "ice", "rank_ice", "rice", "rank_rice", "rank_delta"]
    return comp[cols].sort_values("rank_rice")
