"""
data_processing — Carga, limpieza y exportación de datos.

Pipeline: CSV (raw) → limpieza + optimización de tipos → Parquet (processed).
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Rutas ──────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = _PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"


def to_snake_case(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte los nombres de las columnas a snake_case."""
    df = df.copy()
    df.columns = (
        df.columns.str.replace(" ", "_", regex=False)  # Reemplaza espacios primero
        .str.replace("(?<=[a-z])(?=[A-Z])", "_", regex=True)  # CamelCase a snake_case
        .str.lower()
        .str.strip()
    )
    return df


def process_and_export() -> dict[str, pd.DataFrame]:
    """Pipeline principal: Carga, Limpieza Profunda y Exportación."""

    # Carga con motor PyArrow
    hypo = pd.read_csv(RAW_DIR / "hypotheses_us.csv", sep=";", dtype_backend="pyarrow")
    orders = pd.read_csv(RAW_DIR / "orders_us.csv", dtype_backend="pyarrow")
    visits = pd.read_csv(RAW_DIR / "visits_us.csv", dtype_backend="pyarrow")

    # Estandarización a snake_case (Adiós CamelCase)
    hypo = to_snake_case(hypo)
    orders = to_snake_case(orders)
    visits = to_snake_case(visits)

    # Limpieza de Hipótesis (Tipos optimizados)
    hypo = hypo.astype(
        {
            "reach": "int8[pyarrow]",
            "impact": "int8[pyarrow]",
            "confidence": "int8[pyarrow]",
            "effort": "int8[pyarrow]",
        }
    )

    # Limpieza de Órdenes (Optimización Total)
    orders = orders.assign(
        date=pd.to_datetime(orders["date"]).dt.normalize(),
        group=orders["group"].astype("category"),
        transaction_id=orders["transaction_id"].astype("uint64[pyarrow]"),
        visitor_id=orders["visitor_id"].astype("uint64[pyarrow]"),
        revenue=orders["revenue"].astype("float32[pyarrow]"),
    )

    # Identificar y eliminar solapamiento de usuarios (Integridad A/B)
    users_a = orders.query("group == 'A'")["visitor_id"].unique()
    users_b = orders.query("group == 'B'")["visitor_id"].unique()
    overlapping = np.intersect1d(users_a, users_b)
    orders = orders[~orders["visitor_id"].isin(overlapping)]

    # Limpieza de Visitas
    visits = visits.assign(
        date=pd.to_datetime(visits["date"]).dt.normalize(),
        group=visits["group"].astype("category"),
        visits=visits["visits"].astype("int32[pyarrow]"),
    )

    # Exportación a Parquet
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed_data = {"hypotheses": hypo, "orders": orders, "visits": visits}

    for name, df in processed_data.items():
        df.to_parquet(PROCESSED_DIR / f"{name}.parquet", engine="pyarrow")

    print(f"Procesamiento exitoso. {len(overlapping)} usuarios solapados eliminados.")
    return processed_data


def quick_preview(datasets: dict[str, pd.DataFrame]):
    """Muestra head(2), tipos de datos y dimensiones de cada DataFrame."""
    from IPython.display import display

    for name, df in datasets.items():
        print(f"\n{'─' * 20} DATASET: {name.upper()} {'─' * 20}")
        print(f"Dimensiones: {df.shape[0]:,} filas × {df.shape[1]} columnas")
        display(df.head(2))
        print("\nTipos de datos (dtypes):")
        print(df.dtypes)
        print("─" * 60)
