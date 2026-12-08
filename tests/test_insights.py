import json

import pytest

from atributos import construir_atributos
from insights import (
    calcular_hallazgos,
    construir_prompt,
    contribucion_por_grupo,
    generar_resumen,
    leer_json,
    numeros_del_texto,
    priorizar_hallazgos,
    verificar_resumen,
)

METRICAS = {'prueba': {'recall': 0.65, 'roc_auc': 0.77}}


@pytest.fixture
def hallazgos(poblacion_sintetica):
    return calcular_hallazgos(construir_atributos(poblacion_sintetica), 2025, 1500, METRICAS)


def test_los_aportes_suman_el_cambio_total(poblacion_sintetica, hallazgos):
    df = construir_atributos(poblacion_sintetica)
    titular = next(h for h in hallazgos if h['id'] == 'proporcion_umbral')

    aportes = contribucion_por_grupo(df, 2025, 2024)

    assert aportes['aporte_pp'].sum() == pytest.approx(titular['variacion'], abs=0.01)


def test_cada_hallazgo_tiene_cifra_y_comparacion(hallazgos):
    for h in hallazgos:
        assert {'valor_actual', 'valor_base', 'variacion', 'comparacion', 'relevancia'} <= h.keys()


def test_priorizar_titular_primero_y_modelo_al_final(hallazgos):
    priorizados = priorizar_hallazgos(hallazgos, maximo=5)

    assert priorizados[0]['id'] == 'proporcion_umbral'
    assert priorizados[-1]['id'] == 'modelo'


def test_periodo_sin_anio_anterior(poblacion_sintetica):
    with pytest.raises(ValueError, match="2020"):
        calcular_hallazgos(construir_atributos(poblacion_sintetica), 2021, 1500)


def test_numeros_del_texto_en_espanol():
    texto = "Alcanzó S/ 1 500 el 47,73 % y luego 2.97 pp en 2025; total 1,500."

    assert numeros_del_texto(texto) == ['1500', '47.73', '2.97', '2025', '1500']


def test_verificar_acepta_cifras_de_los_hallazgos_y_detecta_inventadas(hallazgos):
    titular = hallazgos[0]
    correcto = {
        'resumen': f"En 2025 el {titular['valor_actual']} % alcanzó el umbral de S/ 1 500.",
        'recomendacion': 'Priorizar el segmento.'
    }
    redondeado = {
        'resumen': f"Alrededor del {round(titular['valor_actual'], 1)} % alcanzó el umbral.",
        'recomendacion': ''
    }
    inventado = {
        'resumen': "En 2026 crecerá 13.1 % hasta S/ 95 000.",
        'recomendacion': ''
    }

    assert verificar_resumen(correcto, hallazgos, 2025, 1500) == set()
    assert verificar_resumen(redondeado, hallazgos, 2025, 1500) == set()
    assert verificar_resumen(inventado, hallazgos, 2025, 1500) == {2026.0, 13.1, 95000.0}


def test_leer_json_exige_las_claves():
    valido = '```json\n{"resumen": "a", "cifras_usadas": [], "recomendacion": "b"}\n```'

    assert leer_json(valido)['resumen'] == 'a'

    with pytest.raises(ValueError, match="recomendacion"):
        leer_json('{"resumen": "a", "cifras_usadas": []}')


def test_ia_verificada_se_usa(hallazgos):
    titular = hallazgos[0]
    respuesta = json.dumps({
        'resumen': f"El {titular['valor_actual']} % alcanzó el umbral en 2025.",
        'cifras_usadas': [titular['valor_actual']],
        'recomendacion': 'Priorizar los grupos con mayor proporción.'
    })

    resultado = generar_resumen(hallazgos, 2025, 1500, redactar=lambda prompt: respuesta)

    assert resultado['fuente'] == 'ia'
    assert resultado['cifras_no_encontradas'] == []


def test_ia_con_cifra_inventada_usa_plantillas(hallazgos):
    respuesta = json.dumps({
        'resumen': 'El ingreso crecerá 13.1 % en 2026.',
        'cifras_usadas': [13.1],
        'recomendacion': 'Invertir.'
    })

    resultado = generar_resumen(hallazgos, 2025, 1500, redactar=lambda prompt: respuesta)

    assert resultado['fuente'] == 'plantillas'
    assert 13.1 in resultado['cifras_no_encontradas']
    assert str(hallazgos[0]['valor_actual']) in resultado['resumen']


def test_json_invalido_reintenta_una_vez_y_usa_plantillas(hallazgos):
    llamadas = []

    def redactar(prompt):
        llamadas.append(prompt)
        return 'esto no es JSON'

    resultado = generar_resumen(hallazgos, 2025, 1500, redactar=redactar, reintentos=1)

    assert len(llamadas) == 2
    assert resultado['fuente'] == 'plantillas'


def test_error_de_la_api_usa_plantillas(hallazgos):
    def redactar(prompt):
        raise ConnectionError('sin conexión')

    resultado = generar_resumen(hallazgos, 2025, 1500, redactar=redactar)

    assert resultado['fuente'] == 'plantillas'
    assert 'ConnectionError' in resultado['motivo']


def test_prompt_solo_lleva_datos_agregados(hallazgos):
    prompt = construir_prompt(hallazgos, 2025, 1500)

    for parte in ['ROL', 'CONTEXTO', 'DATOS', 'INSTRUCCIONES', 'FORMATO']:
        assert parte in prompt
    assert 'numper' not in prompt
