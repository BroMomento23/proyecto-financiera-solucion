import json

import numpy as np
import pandas as pd
import pytest

from atributos import (
    AgruparOcupacionesRaras,
    ConstruirAtributos,
    ImputarHorasPorGrupo,
    construir_atributos,
    construir_subgrupo_ocupacional,
    tabla_diccionario_atributos,
    tabla_revision_fuga,
)


def test_grupo_ocupacional_sigue_las_reglas():
    crudo = pd.DataFrame({'anio': [2021] * 4, 'p505': [423.0, 15.0, 971.0, np.nan]})

    resultado = construir_atributos(crudo)

    assert resultado['grupo_ocupacional'].iloc[0] == '4'
    assert resultado['grupo_ocupacional'].iloc[1] == '0'      # códigos 11-24 -> grupo 0
    assert resultado['grupo_ocupacional'].iloc[2] == '9'
    assert pd.isna(resultado['grupo_ocupacional'].iloc[3])    # sin código queda ausente


def test_horas_cero_y_99_no_son_validas():
    crudo = pd.DataFrame({'p520': [0.0, 99.0, 48.0, np.nan]})

    resultado = construir_atributos(crudo)

    assert resultado['horas_habituales'].isna().tolist() == [True, True, False, True]
    assert resultado['horas_no_informadas'].tolist() == [1.0, 1.0, 0.0, 1.0]


def test_condicion_laboral_y_original_sin_cambios():
    crudo = pd.DataFrame({'p501': [1.0, 2.0, np.nan]})
    copia = crudo.copy()

    resultado = construir_atributos(crudo)

    assert resultado['condicion_laboral'].iloc[0] == 'Trabajo'
    assert resultado['condicion_laboral'].iloc[1] == 'No trabajo'
    assert pd.isna(resultado['condicion_laboral'].iloc[2])
    pd.testing.assert_frame_equal(crudo, copia)


def test_subgrupo_usa_dos_digitos():
    resultado = construir_subgrupo_ocupacional(pd.DataFrame({'p505': [423.0, 15.0]}))

    assert resultado['subgrupo_ocupacional'].tolist() == ['42', '01']


def test_imputar_horas_aprende_en_fit():
    entrenamiento = pd.DataFrame({
        'grupo_ocupacional': ['2', '2', '9', '9', '9'],
        'horas_habituales': [40.0, 44.0, 60.0, 50.0, np.nan],
    })
    nuevos = pd.DataFrame({
        'grupo_ocupacional': ['2', '9', '5', np.nan],
        'horas_habituales': [np.nan, np.nan, np.nan, 30.0],
    })

    imputador = ImputarHorasPorGrupo().fit(entrenamiento)
    resultado = imputador.transform(nuevos)

    assert imputador.medianas_grupo_ == {'2': 42.0, '9': 55.0}
    assert imputador.mediana_general_ == 47.0
    # grupo visto -> su mediana; grupo no visto -> mediana general; valor presente -> se conserva
    assert resultado['horas_habituales'].tolist() == [42.0, 55.0, 47.0, 30.0]


def test_imputar_horas_no_aprende_de_los_datos_nuevos():
    entrenamiento = pd.DataFrame({'grupo_ocupacional': ['2'], 'horas_habituales': [40.0]})
    nuevos = pd.DataFrame({'grupo_ocupacional': ['2', '2'], 'horas_habituales': [90.0, np.nan]})

    imputador = ImputarHorasPorGrupo().fit(entrenamiento)

    assert imputador.transform(nuevos)['horas_habituales'].tolist() == [90.0, 40.0]


def test_agrupar_ocupaciones_raras_aprende_en_fit():
    entrenamiento = pd.DataFrame({
        'ocupacion_detallada': ['241'] * 3 + ['971'] * 3 + ['972'],
        'grupo_ocupacional': ['2'] * 3 + ['9'] * 4,
    })
    nuevos = pd.DataFrame({
        'ocupacion_detallada': ['241', '972', '511', np.nan],
        'grupo_ocupacional': ['2', '9', '5', np.nan],
    })

    agrupador = AgruparOcupacionesRaras(min_casos=3).fit(entrenamiento)
    resultado = agrupador.transform(nuevos)

    assert agrupador.ocupaciones_frecuentes_ == ['241', '971']
    # frecuente -> su código; rara o nunca vista -> su gran grupo; sin dato -> faltante
    assert resultado['ocupacion'].tolist()[:3] == ['241', 'G9', 'G5']
    assert pd.isna(resultado['ocupacion'].iloc[3])


def test_construir_atributos_exige_columnas_crudas():
    transformador = ConstruirAtributos(columnas_crudas=['anio', 'p501', 'p505', 'p520'])

    with pytest.raises(ValueError, match="Faltan columnas requeridas"):
        transformador.fit(pd.DataFrame({'anio': [2021], 'p501': [1.0]}))


def test_al_menos_cinco_atributos_del_modelo_con_hipotesis(raiz):
    diccionario = tabla_diccionario_atributos()
    del_modelo = diccionario[diccionario['uso'] == 'Modelo']

    assert len(del_modelo) >= 5
    assert del_modelo['hipotesis'].str.len().gt(20).all()

    with open(raiz / 'config.json', encoding='utf-8') as archivo:
        columnas = json.load(archivo)['columnas']

    atributos_config = set(columnas['numericas']) | set(columnas['categoricas'])
    assert atributos_config == set(del_modelo['atributo'])


def test_ninguna_variable_con_fuga_entra_al_modelo(raiz):
    fuga = tabla_revision_fuga()
    excluidas = set(fuga.loc[fuga['decision'].str.startswith('Excluir'), 'variable'])

    with open(raiz / 'config.json', encoding='utf-8') as archivo:
        columnas = json.load(archivo)['columnas']

    usadas = set(columnas['crudas']) | set(columnas['numericas']) | set(columnas['categoricas'])

    assert 'p524a1' in excluidas and 'p523' in excluidas
    assert excluidas.isdisjoint(usadas)
    assert columnas['objetivo'] not in usadas
