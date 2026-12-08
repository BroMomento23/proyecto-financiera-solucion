"""
Transformador de validación de la entrada del pipeline.

ValidarColumnas es el primer paso del pipeline: comprueba que lleguen
las columnas crudas autorizadas y descarta cualquier otra, de modo que
no puedan entrar por error el identificador (numper) ni las variables
con las que se construye el objetivo.
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ValidarColumnas(TransformerMixin, BaseEstimator):
    """
    Transformador personalizado para validar las columnas de entrada.
    """

    def __init__(self, columnas):
        self.columnas = columnas

    def fit(self, X, y=None):
        self._comprobar(X, self.columnas, "Faltan columnas requeridas")

        self.columnas_ = list(self.columnas)

        return self

    def transform(self, X):
        self._comprobar(X, self.columnas_, "Faltan columnas durante la transformación")

        return X[self.columnas_].copy()

    @staticmethod
    def _comprobar(X, columnas, mensaje):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Se esperaba un DataFrame de pandas.")

        faltantes = [columna for columna in columnas if columna not in X.columns]

        if faltantes:
            raise ValueError(f"{mensaje}: {faltantes}")
