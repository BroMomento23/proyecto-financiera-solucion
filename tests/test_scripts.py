import json
import re

import pandas as pd
import pytest
import requests

from extraccion import leer_instantanea_bcrp, obtener_datos_bcrp
from informe import validar_periodo
from preparar import crear_carpetas, leer_argumentos, leer_config, verificar_control

PATRON_CLAVE = re.compile(r'(AIza[0-9A-Za-z_\-]{20,}|AQ\.[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{10,})')


def test_config_sin_claves_ni_rutas_absolutas(raiz):
    texto = (raiz / 'config.json').read_text(encoding='utf-8')
    config = json.loads(texto)

    assert not PATRON_CLAVE.search(texto)
    assert '/content/drive' not in texto and ':\\' not in texto
    # la configuración solo nombra la variable de entorno, nunca la clave
    assert config['ia']['variable_entorno'] == 'GEMINI_API_KEY'


def test_modulos_sin_rutas_absolutas_ni_claves(raiz):
    for modulo in raiz.glob('*.py'):
        texto = modulo.read_text(encoding='utf-8')
        assert '/content/drive' not in texto, modulo.name
        assert 'C:\\Users' not in texto, modulo.name
        assert not PATRON_CLAVE.search(texto), modulo.name


def test_leer_config_resuelve_la_raiz(raiz):
    config = leer_config(raiz / 'config.json')

    assert config['raiz'] == raiz
    assert config['proyecto']['umbral_ingreso'] == 1500


def test_config_inexistente_da_mensaje_claro(tmp_path):
    with pytest.raises(FileNotFoundError, match="configuración"):
        leer_config(tmp_path / 'no_existe.json')


def test_argumentos_de_preparar():
    args = leer_argumentos(['--config', 'config.json', '--actualizar'])

    assert args.config == 'config.json'
    assert args.actualizar is True
    assert args.desde_sav is None


def test_cifra_de_control_que_no_cuadra_detiene_el_proceso():
    verificar_control('filas', 100, {'filas': 100})

    with pytest.raises(ValueError, match="no cuadra"):
        verificar_control('filas', 99, {'filas': 100})


@pytest.mark.parametrize('texto', ['2025-12', '25', 'diciembre', '2021', '2026'])
def test_periodo_invalido(texto):
    with pytest.raises(ValueError):
        validar_periodo(texto, [2021, 2025])


def test_periodo_valido():
    assert validar_periodo('2025', [2021, 2025]) == 2025


def test_bcrp_se_lee_de_la_instantanea_sin_red(raiz, monkeypatch):
    def sin_red(*args, **kwargs):
        raise AssertionError('No debe consultarse la API cuando existe la instantánea')

    monkeypatch.setattr(requests, 'get', sin_red)
    config = leer_config(raiz / 'config.json')
    instantanea = raiz / config['fuentes']['bcrp']['instantanea']

    df, ruta = obtener_datos_bcrp('PM05217PA', 2021, 2025, instantanea)

    assert ruta == instantanea
    assert df['anio'].tolist() == [2021, 2022, 2023, 2024, 2025]


def test_instantanea_bcrp_incompleta(tmp_path):
    ruta = tmp_path / 'bcrp.json'
    ruta.write_text(json.dumps({
        'fecha_consulta': '2026-11-15',
        'datos': {'periods': [{'name': '2024', 'values': ['2.35']}]}
    }), encoding='utf-8')

    with pytest.raises(ValueError, match="Periodo incompleto"):
        leer_instantanea_bcrp(ruta, 2021, 2025)


def test_crear_carpetas_crea_las_que_faltan(tmp_path):
    (tmp_path / 'datos').mkdir()
    config = {
        'raiz': tmp_path,
        'carpetas': {'datos': 'datos', 'datos_api': 'datos_api', 'datos_web': 'datos_web',
                     'modelos': 'modelos', 'salida': 'salida'}
    }

    creadas = crear_carpetas(config)

    assert sorted(creadas) == ['datos_api', 'datos_web', 'modelos', 'salida']
    assert all((tmp_path / c).is_dir() for c in config['carpetas'].values())
    assert crear_carpetas(config) == []      # segunda vez: no hay nada que crear
