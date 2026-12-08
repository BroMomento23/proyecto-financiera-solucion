import numpy as np
import pandas as pd
import pytest

from preparacion import (
    crear_linea_base,
    crear_pipeline_desde_config,
    evaluar_validacion_cruzada,
    separar_entrenamiento_prueba,
)


def test_separacion_sin_personas_compartidas(poblacion_sintetica):
    entrenamiento, prueba, compartidas = separar_entrenamiento_prueba(poblacion_sintetica, 2025)

    assert compartidas > 0
    assert set(prueba['anio']) == {2025}
    assert entrenamiento['anio'].max() < 2025
    assert set(entrenamiento['numper']).isdisjoint(set(prueba['numper']))


def test_pipeline_recibe_datos_crudos_con_faltantes(poblacion_sintetica, config_columnas):
    crudas = config_columnas['columnas']['crudas']
    X = poblacion_sintetica[crudas]
    y = poblacion_sintetica['ingreso_superior_umbral']

    pipeline = crear_pipeline_desde_config(config_columnas).fit(X, y)

    nuevos = pd.DataFrame({
        'anio': [2025, np.nan],
        'p501': [1.0, np.nan],
        'p505': [241.0, np.nan],
        'p520': [np.nan, 99.0],
    })
    probabilidad = pipeline.predict_proba(nuevos)[:, 1]

    assert list(pipeline.named_steps) == [
        'validar', 'atributos', 'imputar_horas', 'agrupar_ocupaciones',
        'preprocesamiento', 'clasificador'
    ]
    assert pipeline.named_steps['preprocesamiento'].remainder == 'drop'
    assert np.isfinite(probabilidad).all()


def test_columnas_extra_no_cambian_la_prediccion(poblacion_sintetica, config_columnas):
    crudas = config_columnas['columnas']['crudas']
    X = poblacion_sintetica[crudas]
    y = poblacion_sintetica['ingreso_superior_umbral']
    pipeline = crear_pipeline_desde_config(config_columnas).fit(X, y)

    con_extra = poblacion_sintetica[crudas + ['numper', 'ingreso_mensual_2025']]

    np.testing.assert_array_equal(
        pipeline.predict_proba(X),
        pipeline.predict_proba(con_extra)
    )


def test_pipeline_falla_con_mensaje_claro_si_falta_una_columna(poblacion_sintetica, config_columnas):
    crudas = config_columnas['columnas']['crudas']
    pipeline = crear_pipeline_desde_config(config_columnas).fit(
        poblacion_sintetica[crudas], poblacion_sintetica['ingreso_superior_umbral']
    )

    with pytest.raises(ValueError, match="p505"):
        pipeline.predict(poblacion_sintetica[['anio', 'p501', 'p520']])


def test_validacion_cruzada_compara_con_la_linea_base(poblacion_sintetica, config_columnas):
    entrenamiento, _, _ = separar_entrenamiento_prueba(poblacion_sintetica, 2025)
    crudas = config_columnas['columnas']['crudas']

    resultado = evaluar_validacion_cruzada(
        {'linea_base': crear_linea_base(crudas), 'modelo': crear_pipeline_desde_config(config_columnas)},
        entrenamiento[crudas],
        entrenamiento['ingreso_superior_umbral'],
        entrenamiento['numper'],
        n_particiones=3
    )
    auc = resultado[resultado['metrica'] == 'roc_auc'].set_index('modelo')['promedio']

    assert set(resultado['modelo']) == {'linea_base', 'modelo'}
    assert auc['linea_base'] == pytest.approx(0.5)
    assert auc['modelo'] > auc['linea_base']
