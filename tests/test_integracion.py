import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from integracion import (
    calcular_ingresos_reales,
    calcular_ipc_anual,
    construir_poblacion_analitica,
    contrastar_ipc_bcrp,
    convertir_formato_longitudinal,
    integrar_ipc,
)

TABLA_IPC = pd.DataFrame({
    'Año': [2024, 2025],
    'IPC_promedio_anual': [100.0, 110.0],
    'factor_actualizacion': [1.1, 1.0],
})


def _excel_ipc(ruta, meses_2025=12):
    """Excel con la estructura del IPC del INEI (encabezado en la fila 4)."""
    libro = Workbook()
    hoja = libro.active
    hoja.title = 'Base Dic.2021'
    hoja.append(['IPC nacional'])
    hoja.append([])
    hoja.append([])
    hoja.append(['Año', 'Mes', 'Índice', 'Mensual', 'Acumulada', 'Anual'])

    for anio, indice, meses in [(2024, 100.0, 12), (2025, 110.0, meses_2025)]:
        for mes in range(meses):
            hoja.append([anio if mes == 0 else None, f'Mes {mes + 1}', indice, 0, 0, '-'])

    libro.save(ruta)


def test_calcular_ipc_anual_desde_excel(tmp_path):
    ruta = tmp_path / 'ipc.xlsx'
    _excel_ipc(ruta)

    tabla = calcular_ipc_anual(ruta, anio_base=2025, anio_inicio=2024)

    assert tabla['Año'].tolist() == [2024, 2025]
    assert tabla['factor_actualizacion'].tolist() == pytest.approx([1.1, 1.0])


def test_calcular_ipc_anual_exige_doce_meses(tmp_path):
    ruta = tmp_path / 'ipc.xlsx'
    _excel_ipc(ruta, meses_2025=10)

    with pytest.raises(ValueError, match="12 meses"):
        calcular_ipc_anual(ruta, anio_base=2025, anio_inicio=2024)


def test_integrar_ipc_conserva_filas_y_valida():
    datos = pd.DataFrame({'anio': [2024, 2025, 2025]})

    resultado = integrar_ipc(datos, TABLA_IPC)

    assert len(resultado) == 3
    assert resultado['factor_actualizacion'].tolist() == [1.1, 1.0, 1.0]


def test_integrar_ipc_falla_si_falta_un_anio():
    with pytest.raises(ValueError, match="sin factor"):
        integrar_ipc(pd.DataFrame({'anio': [2023, 2025]}), TABLA_IPC)


def test_contraste_con_bcrp_respeta_la_tolerancia():
    bcrp = pd.DataFrame({'anio': [2025], 'valor': [9.8]})

    contraste = contrastar_ipc_bcrp(TABLA_IPC, bcrp, tolerancia_pp=1.0)

    assert contraste['variacion_inei'].iloc[0] == pytest.approx(10.0)
    assert contraste['diferencia_pp'].iloc[0] == pytest.approx(0.2)

    with pytest.raises(ValueError, match="difieren"):
        contrastar_ipc_bcrp(TABLA_IPC, pd.DataFrame({'anio': [2025], 'valor': [5.0]}), 1.0)


def test_contraste_falla_si_falta_un_anio_del_bcrp():
    with pytest.raises(ValueError, match="Faltan datos del BCRP"):
        contrastar_ipc_bcrp(TABLA_IPC, pd.DataFrame({'anio': [2024], 'valor': [1.0]}), 1.0)


def test_formato_longitudinal_una_fila_por_anio():
    ancho = pd.DataFrame({'numper': [1.0, 2.0]})
    for sufijo in ['21', '22', '23', '24', '25']:
        for variable in ['p501', 'p505', 'p520', 'p523', 'p524a1']:
            ancho[f'{variable}_{sufijo}'] = 1.0
    ancho['p522a_21'] = 3.0

    largo = convertir_formato_longitudinal(ancho)

    assert len(largo) == 2 * 5
    assert sorted(largo['anio'].unique().tolist()) == [2021, 2022, 2023, 2024, 2025]
    assert largo.loc[largo['anio'] == 2021, 'p522a'].eq(3.0).all()
    assert largo.loc[largo['anio'] == 2023, 'p522a'].isna().all()


def test_ingreso_mensual_real():
    datos = pd.DataFrame({
        'p523': [2.0, 4.0, np.nan],
        'p524a1': [100.0, 1000.0, np.nan],
        'factor_actualizacion': [1.1, 1.0, 1.0],
    })

    resultado = calcular_ingresos_reales(datos)

    assert resultado['ingreso_mensual_estimado'].iloc[0] == pytest.approx(433.0)
    assert resultado['ingreso_mensual_2025'].iloc[0] == pytest.approx(476.3)
    assert resultado['ingreso_mensual_2025'].iloc[1] == pytest.approx(1000.0)
    assert pd.isna(resultado['ingreso_mensual_2025'].iloc[2])


def test_frecuencia_de_pago_desconocida_detiene_el_proceso():
    datos = pd.DataFrame({'p523': [7.0], 'p524a1': [100.0], 'factor_actualizacion': [1.0]})

    with pytest.raises(ValueError, match="sin factor definido"):
        calcular_ingresos_reales(datos)


def test_umbral_incluye_el_valor_exacto():
    datos = pd.DataFrame({'ingreso_mensual_2025': [1499.99, 1500.0, np.nan]})

    poblacion = construir_poblacion_analitica(datos, umbral_ingreso=1500)

    assert len(poblacion) == 2
    assert poblacion['ingreso_superior_umbral'].tolist() == [0, 1]
