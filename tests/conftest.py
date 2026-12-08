"""
Configuración común de las pruebas.

Las pruebas no usan red ni los datos reales: trabajan con tablas pequeñas
construidas aquí, de modo que python -m pytest -q corre en segundos.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))


@pytest.fixture
def raiz():
    return RAIZ


@pytest.fixture
def poblacion_sintetica():
    """
    Población analítica pequeña con la misma estructura que la real:
    numper, anio, p501, p505, p520 e ingreso_superior_umbral.
    """
    rng = np.random.default_rng(0)
    filas = []
    codigos = [15, 241, 312, 411, 522, 611, 713, 832, 921, 971]

    for anio in range(2021, 2026):
        for i in range(400):
            codigo = codigos[i % len(codigos)]
            grupo = 0 if codigo < 100 else codigo // 100
            prob = 0.85 - grupo * 0.07 + (anio - 2021) * 0.01
            filas.append({
                'numper': float(i + (anio - 2021) * 250),
                'anio': anio,
                'p501': 1.0 if rng.random() < 0.95 else 2.0,
                'p505': float(codigo),
                'p520': float(rng.integers(10, 60)) if rng.random() < 0.2 else np.nan,
                'ingreso_mensual_2025': 2000.0 if rng.random() < prob else 900.0,
            })

    df = pd.DataFrame(filas)
    df['ingreso_superior_umbral'] = (df['ingreso_mensual_2025'] >= 1500).astype(int)

    return df


@pytest.fixture
def config_columnas():
    return {
        'columnas': {
            'identificador': 'numper',
            'objetivo': 'ingreso_superior_umbral',
            'crudas': ['anio', 'p501', 'p505', 'p520'],
            'numericas': ['anio', 'horas_habituales', 'horas_no_informadas'],
            'categoricas': ['condicion_laboral', 'ocupacion']
        },
        'modelo': {'max_iter': 1000, 'random_state': 42, 'particiones': 3, 'min_casos_ocupacion': 30}
    }
