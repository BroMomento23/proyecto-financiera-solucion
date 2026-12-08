"""
Preparación de datos, pipeline de clasificación y evaluación.

El pipeline recibe las columnas crudas de ENAHO y hace toda la
preparación dentro: validación de columnas, construcción de atributos,
imputación, escalado y codificación. Así, todo lo que se aprende de los
datos (medianas, modas, medias, categorías) sale solo del entrenamiento.

Las listas de columnas no se escriben aquí: llegan desde config.json.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from atributos import AgruparOcupacionesRaras, ConstruirAtributos, ImputarHorasPorGrupo
from transformaciones import ValidarColumnas

METRICAS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# La línea base nunca predice la clase positiva: su precision y su F1 se
# definen como 0 en lugar de emitir una advertencia.
ESCORERS = {
    'accuracy': 'accuracy',
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0),
    'f1': make_scorer(f1_score, zero_division=0),
    'roc_auc': 'roc_auc',
}


def crear_preprocesador(variables_numericas, variables_categoricas):
    """
    Construye el preprocesador para variables numéricas y categóricas.

    Con remainder='drop', cualquier columna que no esté en las listas se
    descarta y no llega al clasificador.
    """
    pipeline_numerico = Pipeline(steps=[
        ('imputacion', SimpleImputer(strategy='median')),
        ('escalado', StandardScaler())
    ])

    pipeline_categorico = Pipeline(steps=[
        ('imputacion', SimpleImputer(strategy='most_frequent')),
        ('codificacion', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocesador = ColumnTransformer(
        transformers=[
            ('numericas', pipeline_numerico, list(variables_numericas)),
            ('categoricas', pipeline_categorico, list(variables_categoricas))
        ],
        remainder='drop'
    )

    return preprocesador


def crear_pipeline_clasificacion(columnas_crudas, variables_numericas,
                                 variables_categoricas, max_iter=1000,
                                 random_state=42, min_casos_ocupacion=30):
    """
    Construye el pipeline completo de clasificación.

    Pasos:
        validar: exige las columnas crudas y descarta las demás.
        atributos: construye los atributos desde las columnas crudas.
        imputar_horas: completa las horas con la mediana de su grupo
            (solo si horas_habituales es una variable del modelo).
        agrupar_ocupaciones: conserva las ocupaciones frecuentes y agrupa
            las demás en su gran grupo (solo si ocupacion es una variable).
        preprocesamiento: imputación, escalado y codificación.
        clasificador: regresión logística.
    """
    pasos = [
        ('validar', ValidarColumnas(columnas=list(columnas_crudas))),
        ('atributos', ConstruirAtributos(columnas_crudas=list(columnas_crudas))),
    ]

    if 'horas_habituales' in variables_numericas:
        pasos.append(('imputar_horas', ImputarHorasPorGrupo()))

    if 'ocupacion' in variables_categoricas:
        pasos.append(('agrupar_ocupaciones', AgruparOcupacionesRaras(min_casos=min_casos_ocupacion)))

    pasos += [
        ('preprocesamiento', crear_preprocesador(variables_numericas, variables_categoricas)),
        ('clasificador', LogisticRegression(max_iter=max_iter, random_state=random_state)),
    ]

    return Pipeline(steps=pasos)


def crear_pipeline_desde_config(config, columnas=None):
    """
    Construye el pipeline con las columnas y parámetros de config.json.

    Parámetros:
        config (dict): configuración del proyecto.
        columnas (dict, opcional): otra configuración de columnas con las
            claves crudas, numericas y categoricas (para comparar variantes).
    """
    columnas = columnas or config['columnas']
    modelo = config['modelo']

    return crear_pipeline_clasificacion(
        columnas_crudas=columnas['crudas'],
        variables_numericas=columnas['numericas'],
        variables_categoricas=columnas['categoricas'],
        max_iter=modelo['max_iter'],
        random_state=modelo['random_state'],
        min_casos_ocupacion=modelo.get('min_casos_ocupacion', 30)
    )


def crear_linea_base(columnas_crudas):
    """Línea base: predice siempre la clase más frecuente del entrenamiento."""
    return Pipeline(steps=[
        ('validar', ValidarColumnas(columnas=list(columnas_crudas))),
        ('clasificador', DummyClassifier(strategy='most_frequent'))
    ])


def separar_entrenamiento_prueba(df, anio_prueba, columna_id='numper', columna_anio='anio'):
    """
    Separación temporal: los años anteriores entrenan y anio_prueba evalúa.

    Como la base es un panel, se retiran del entrenamiento todas las
    personas que también aparecen en el año de prueba.

    Retorna:
        tuple: (entrenamiento, prueba, número de personas compartidas retiradas).
    """
    periodo_entrenamiento = df[df[columna_anio] < anio_prueba]
    prueba = df[df[columna_anio] == anio_prueba].copy()

    if prueba.empty:
        raise ValueError(f"No hay observaciones del año de prueba {anio_prueba}.")

    compartidas = set(periodo_entrenamiento[columna_id]) & set(prueba[columna_id])

    entrenamiento = periodo_entrenamiento[
        ~periodo_entrenamiento[columna_id].isin(compartidas)
    ].copy()

    if not set(entrenamiento[columna_id]).isdisjoint(set(prueba[columna_id])):
        raise ValueError("Quedaron personas compartidas entre entrenamiento y prueba.")

    return entrenamiento, prueba, len(compartidas)


def evaluar_validacion_cruzada(modelos, X, y, grupos, n_particiones=5):
    """
    Validación cruzada agrupada por persona para varios modelos.

    Todos los modelos usan las mismas particiones (GroupKFold), y cada
    pipeline aprende su preparación dentro de cada partición.

    Parámetros:
        modelos (dict): nombre -> pipeline sin entrenar.
        X (DataFrame): columnas crudas del entrenamiento.
        y (Series): variable objetivo.
        grupos (Series): identificador de la persona.
        n_particiones (int): número de particiones.

    Retorna:
        DataFrame: promedio y desviación estándar de cada métrica por modelo.
    """
    particiones = GroupKFold(n_splits=n_particiones)
    filas = []

    for nombre, modelo in modelos.items():
        resultados = cross_validate(
            modelo, X, y,
            groups=grupos,
            cv=particiones,
            scoring=ESCORERS
        )

        for metrica in METRICAS:
            valores = resultados[f'test_{metrica}']
            filas.append({
                'modelo': nombre,
                'metrica': metrica,
                'promedio': float(np.mean(valores)),
                'desv_est': float(np.std(valores))
            })

    return pd.DataFrame(filas)


def evaluar_prueba(modelo, X_prueba, y_prueba):
    """
    Métricas del modelo entrenado sobre el conjunto de prueba.

    Retorna:
        dict: métricas y matriz de confusión [[VN, FP], [FN, VP]].
    """
    probabilidad = modelo.predict_proba(X_prueba)[:, 1]
    prediccion = (probabilidad >= 0.5).astype(int)

    return {
        'accuracy': float(accuracy_score(y_prueba, prediccion)),
        'precision': float(precision_score(y_prueba, prediccion, zero_division=0)),
        'recall': float(recall_score(y_prueba, prediccion, zero_division=0)),
        'f1': float(f1_score(y_prueba, prediccion, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_prueba, probabilidad)),
        'matriz_confusion': confusion_matrix(y_prueba, prediccion, labels=[0, 1]).tolist(),
        'observaciones': int(len(y_prueba))
    }
