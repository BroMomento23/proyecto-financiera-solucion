"""
Limpieza e integración de las fuentes del proyecto Financiera Solución.

Reúne el IPC del INEI con la base ENAHO, contrasta el IPC con la serie
del BCRP, convierte la base a formato longitudinal, estima los ingresos
reales y define la población analítica con su variable objetivo.

Cada unión se valida: si se pierden o duplican filas, o si algún registro
queda sin pareja, la función se detiene con un mensaje claro.
"""

from pathlib import Path

import pandas as pd

# Equivalencia de la frecuencia de pago (P523) a meses.
# Constante de dominio definida en el Avance 2; config.json puede sustituirla.
FACTORES_PAGO = {
    1: 30,    # Diario
    2: 4.33,  # Semanal
    3: 2,     # Quincenal
    4: 1      # Mensual
}


def calcular_ipc_anual(ruta_ipc, anio_base=2025, anio_inicio=2021,
                       hoja='Base Dic.2021', fila_encabezado=3):
    """
    Calcula el promedio anual del IPC y los factores de actualización.

    Parámetros:
        ruta_ipc (str o Path): ruta del Excel oficial del IPC.
        anio_base (int): año de referencia para expresar los valores constantes.
        anio_inicio (int): primer año del periodo de estudio.
        hoja (str): hoja del Excel con la serie.
        fila_encabezado (int): fila donde están los nombres de columna.

    Retorna:
        pandas.DataFrame: IPC promedio anual y factor de actualización.
    """
    ruta = Path(ruta_ipc)

    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo IPC: {ruta}")

    df = pd.read_excel(ruta, sheet_name=hoja, header=fila_encabezado)

    columnas_esperadas = {'Año', 'Índice'}
    if not columnas_esperadas.issubset(df.columns):
        raise ValueError(
            f"El Excel del IPC no tiene las columnas {sorted(columnas_esperadas)} "
            f"en la hoja '{hoja}'. Revise el formato del archivo."
        )

    # Completar los años que aparecen únicamente al inicio de cada bloque
    df['Año'] = df['Año'].ffill()

    # Seleccionar el periodo y normalizar el año
    df = df[df['Año'].between(anio_inicio, anio_base)].copy()
    df['Año'] = df['Año'].astype(int)

    # Validar que existan 12 observaciones por año
    conteo = df.groupby('Año')['Índice'].count()
    anios_esperados = list(range(anio_inicio, anio_base + 1))
    incompletos = [anio for anio in anios_esperados if conteo.get(anio, 0) != 12]

    if incompletos:
        raise ValueError(
            f"La serie IPC no contiene 12 meses en los años: {incompletos}."
        )

    df_anual = (
        df.groupby('Año')['Índice']
        .mean()
        .reset_index()
        .rename(columns={'Índice': 'IPC_promedio_anual'})
    )

    ipc_base = df_anual.loc[df_anual['Año'] == anio_base, 'IPC_promedio_anual'].iloc[0]

    df_anual['factor_actualizacion'] = ipc_base / df_anual['IPC_promedio_anual']

    return df_anual


def integrar_ipc(df, tabla_ipc, columna_anio='anio'):
    """
    Incorpora los factores de actualización del IPC a un DataFrame.

    La unión es de muchos a uno por año y se valida de tres formas:
    validate='many_to_one', mismo número de filas antes y después, y
    ningún registro sin factor.

    Retorna:
        DataFrame: datos integrados con el factor de actualización.
    """
    if columna_anio not in df.columns:
        raise ValueError(f"No existe la columna {columna_anio}.")

    resultado = df.merge(
        tabla_ipc[['Año', 'IPC_promedio_anual', 'factor_actualizacion']],
        left_on=columna_anio,
        right_on='Año',
        how='left',
        validate='many_to_one'
    )

    resultado = resultado.drop(columns=['Año'])

    if len(resultado) != len(df):
        raise ValueError(
            f"La unión con el IPC cambió el número de filas: {len(df)} -> {len(resultado)}"
        )

    sin_factor = int(resultado['factor_actualizacion'].isna().sum())

    if sin_factor > 0:
        anios = sorted(resultado.loc[resultado['factor_actualizacion'].isna(), columna_anio].unique())
        raise ValueError(
            f"{sin_factor} registros quedaron sin factor de actualización (años {anios})."
        )

    return resultado


def contrastar_ipc_bcrp(tabla_ipc, df_bcrp, tolerancia_pp=1.0):
    """
    Une por año la variación anual del IPC del INEI con la serie del BCRP.

    La serie del BCRP (variación porcentual del IPC promedio anual) no se
    usa para deflactar: sirve como verificación independiente de que los
    factores calculados con el INEI son coherentes. La unión es uno a uno.

    Parámetros:
        tabla_ipc (DataFrame): salida de calcular_ipc_anual.
        df_bcrp (DataFrame): serie del BCRP con las columnas anio y valor.
        tolerancia_pp (float): diferencia máxima aceptada, en puntos porcentuales.

    Retorna:
        DataFrame: variaciones de ambas fuentes y su diferencia por año.
    """
    inei = tabla_ipc[['Año', 'IPC_promedio_anual']].sort_values('Año').copy()
    inei['variacion_inei'] = inei['IPC_promedio_anual'].pct_change() * 100

    # El primer año no tiene variación porque falta el año anterior
    inei = inei.dropna(subset=['variacion_inei'])

    contraste = inei.merge(
        df_bcrp.rename(columns={'valor': 'variacion_bcrp'}),
        left_on='Año',
        right_on='anio',
        how='left',
        validate='one_to_one'
    )

    if len(contraste) != len(inei):
        raise ValueError("La unión con el BCRP cambió el número de años.")

    if contraste['variacion_bcrp'].isna().any():
        faltan = contraste.loc[contraste['variacion_bcrp'].isna(), 'Año'].tolist()
        raise ValueError(f"Faltan datos del BCRP para los años {faltan}.")

    contraste['anio'] = contraste['Año']
    contraste['diferencia_pp'] = contraste['variacion_inei'] - contraste['variacion_bcrp']

    diferencia_maxima = contraste['diferencia_pp'].abs().max()

    if diferencia_maxima > tolerancia_pp:
        raise ValueError(
            f"El IPC del INEI y la serie del BCRP difieren en {diferencia_maxima:.2f} pp, "
            f"más que la tolerancia de {tolerancia_pp} pp."
        )

    return contraste[['anio', 'variacion_inei', 'variacion_bcrp', 'diferencia_pp']].reset_index(drop=True)


def convertir_formato_longitudinal(df, anio_inicio=2021, anio_fin=2025):
    """
    Convierte la base ENAHO de formato ancho a formato longitudinal.

    Genera una observación por registro y año.
    """
    variables_base = ['p501', 'p505', 'p520', 'p523', 'p524a1']

    resultados = []

    for anio in range(anio_inicio, anio_fin + 1):

        sufijo = str(anio)[-2:]

        columnas = ['numper'] + [f'{variable}_{sufijo}' for variable in variables_base]

        faltantes = [columna for columna in columnas if columna not in df.columns]

        if faltantes:
            raise ValueError(f"Faltan columnas para {anio}: {faltantes}")

        df_anio = df[columnas].copy()
        df_anio.columns = ['numper'] + variables_base

        # Modalidad de trabajo: solo existe en 2021 y 2022.
        # En los demás años la columna se completa con NaN al concatenar.
        columna_modalidad = f'p522a_{sufijo}'

        if columna_modalidad in df.columns:
            df_anio['p522a'] = df[columna_modalidad]

        df_anio['anio'] = anio

        resultados.append(df_anio)

    df_longitudinal = pd.concat(resultados, ignore_index=True)

    if 'p522a' not in df_longitudinal.columns:
        df_longitudinal['p522a'] = float('nan')

    columnas_finales = [
        'numper', 'anio', 'p501', 'p505',
        'p520', 'p522a', 'p523', 'p524a1'
    ]

    return df_longitudinal[columnas_finales]


def calcular_ingresos_reales(df, factores_pago=None):
    """
    Estima ingresos mensuales y los expresa en soles constantes del año base.

    La conversión por frecuencia es una aproximación analítica.

    Parámetros:
        df (DataFrame): datos con p523, p524a1 y factor_actualizacion.
        factores_pago (dict, opcional): código de P523 -> veces por mes.
    """
    if factores_pago is None:
        factores_pago = FACTORES_PAGO

    factores_pago = {int(codigo): float(factor) for codigo, factor in factores_pago.items()}

    codigos = set(df['p523'].dropna().astype(int).unique())
    no_contemplados = codigos - set(factores_pago)

    if no_contemplados:
        raise ValueError(
            f"Frecuencias de pago (P523) sin factor definido: {sorted(no_contemplados)}"
        )

    resultado = df.copy()

    resultado['factor_pago'] = resultado['p523'].map(factores_pago)

    resultado['ingreso_mensual_estimado'] = resultado['p524a1'] * resultado['factor_pago']

    resultado['ingreso_mensual_2025'] = (
        resultado['ingreso_mensual_estimado'] * resultado['factor_actualizacion']
    )

    return resultado


def construir_poblacion_analitica(df, umbral_ingreso=1500):
    """
    Construye la población con ingresos disponibles y define una
    variable objetivo binaria: 1 si el ingreso mensual en soles del año
    base alcanza el umbral, 0 en caso contrario.
    """
    resultado = df[df['ingreso_mensual_2025'].notna()].copy()

    resultado['ingreso_superior_umbral'] = (
        resultado['ingreso_mensual_2025'] >= umbral_ingreso
    ).astype(int)

    return resultado.reset_index(drop=True)
