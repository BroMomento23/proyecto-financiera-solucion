"""
Ingeniería de atributos y transformadores propios de Financiera Solución.

Contiene:
    - Las reglas que construyen cada atributo a partir de las columnas
      crudas de ENAHO (construir_atributos, construir_subgrupo_ocupacional).
    - La hipótesis de negocio de cada atributo y la revisión de fuga de
      información (constantes de dominio DICCIONARIO_ATRIBUTOS y REVISION_FUGA).
    - Tres transformadores propios que forman parte del pipeline:
        ConstruirAtributos: aplica las reglas dentro del pipeline, de modo
            que el pipeline recibe los datos crudos.
        ImputarHorasPorGrupo: aprende en fit la mediana de horas de cada
            grupo ocupacional y la usa para completar las horas faltantes.
        AgruparOcupacionesRaras: aprende en fit qué ocupaciones tienen
            suficientes casos y agrupa las demás en su gran grupo.

No incorpora variables utilizadas para construir el objetivo.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Hipótesis de negocio y revisión de fuga (constantes de dominio)
# ---------------------------------------------------------------------------

DICCIONARIO_ATRIBUTOS = [
    {
        'atributo': 'anio',
        'origen': 'anio',
        'tipo': 'Numérico',
        'hipotesis': 'Las condiciones económicas y laborales cambian entre años; '
                     'tratado como número permite proyectar a un año no visto (2025).',
        'uso': 'Modelo'
    },
    {
        'atributo': 'condicion_laboral',
        'origen': 'p501',
        'tipo': 'Categórico',
        'hipotesis': 'Quien trabajó en la semana de referencia tiene un ingreso más '
                     'regular y mayor probabilidad de alcanzar el umbral.',
        'uso': 'Modelo'
    },
    {
        'atributo': 'ocupacion',
        'origen': 'p505',
        'tipo': 'Categórico',
        'hipotesis': 'La ocupación concreta es la señal más directa del nivel de ingreso; '
                     'los códigos con menos de 30 casos en el entrenamiento se agrupan en '
                     'su gran grupo para no crear categorías inestables.',
        'uso': 'Modelo'
    },
    {
        'atributo': 'horas_habituales',
        'origen': 'p520',
        'tipo': 'Numérico',
        'hipotesis': 'Más horas habituales de trabajo se asocian con un ingreso mensual '
                     'mayor. Se completa con la mediana de su grupo ocupacional.',
        'uso': 'Modelo'
    },
    {
        'atributo': 'horas_no_informadas',
        'origen': 'p520',
        'tipo': 'Binario',
        'hipotesis': 'No informar las horas refleja un tipo de empleo distinto y, por '
                     'tanto, otro perfil de ingreso.',
        'uso': 'Modelo'
    },
    {
        'atributo': 'grupo_ocupacional',
        'origen': 'p505',
        'tipo': 'Categórico',
        'hipotesis': 'Los grandes grupos ocupacionales tienen perfiles de ingreso '
                     'distintos y son segmentos que el área comercial puede usar.',
        'uso': 'Auxiliar: segmentos del informe, imputación de horas y agrupación de ocupaciones raras'
    },
    {
        'atributo': 'ocupacion_detallada',
        'origen': 'p505',
        'tipo': 'Categórico',
        'hipotesis': 'La ocupación específica aporta más detalle que el gran grupo.',
        'uso': 'Reemplazado por ocupacion: 317 códigos, 151 con menos de 30 casos'
    },
    {
        'atributo': 'subgrupo_ocupacional',
        'origen': 'p505',
        'tipo': 'Categórico',
        'hipotesis': 'Una clasificación intermedia podría separar perfiles dentro de un '
                     'mismo gran grupo.',
        'uso': 'Descartado: ocupacion ya conserva el detalle de los códigos frecuentes'
    },
]

REVISION_FUGA = [
    ['anio', 'Incluir', 'Contexto temporal conocido al momento de predecir'],
    ['condicion_laboral', 'Incluir', 'Derivado de p501; no interviene en el objetivo'],
    ['ocupacion', 'Incluir', 'Derivado de p505; no interviene en el objetivo'],
    ['horas_habituales', 'Incluir', 'Derivado de p520; no interviene en el objetivo'],
    ['horas_no_informadas', 'Incluir', 'Indicador de ausencia de p520'],
    ['grupo_ocupacional', 'Auxiliar', 'Derivado de p505; segmentos del informe e imputación'],
    ['ocupacion_detallada', 'Descartar', 'Sin fuga; reemplazado por ocupacion'],
    ['subgrupo_ocupacional', 'Descartar', 'Sin fuga; ocupacion ya conserva el detalle'],
    ['p522a', 'Descartar', 'Sin fuga; solo existe en 2021 y 2022'],
    ['factor_pago', 'Excluir por fuga', 'Sale de p523 y multiplica el ingreso que define el objetivo'],
    ['p523', 'Excluir por fuga', 'Frecuencia de pago: participa en la conversión del ingreso'],
    ['p524a1', 'Excluir por fuga', 'Importe declarado con el que se construye el objetivo'],
    ['ingreso_mensual_estimado', 'Excluir por fuga', 'Derivado del ingreso declarado'],
    ['ingreso_mensual_2025', 'Excluir por fuga', 'Determina la variable objetivo'],
    ['IPC_promedio_anual', 'Excluir por fuga', 'Participa en el cálculo del objetivo'],
    ['factor_actualizacion', 'Excluir por fuga', 'Participa en el cálculo del objetivo'],
    ['numper', 'Excluir', 'Identificador de la persona; solo se usa para agrupar'],
]


def tabla_diccionario_atributos():
    """Devuelve el diccionario de atributos como DataFrame."""
    return pd.DataFrame(DICCIONARIO_ATRIBUTOS)


def tabla_revision_fuga():
    """Devuelve la revisión de fuga de información como DataFrame."""
    return pd.DataFrame(REVISION_FUGA, columns=['variable', 'decision', 'justificacion'])


# ---------------------------------------------------------------------------
# Reglas de construcción
# ---------------------------------------------------------------------------

def _como_texto(serie):
    """Columna de texto (tipo object) con NaN en los valores ausentes."""
    resultado = pd.Series(np.nan, index=serie.index, dtype=object)
    validos = serie.notna()
    resultado[validos] = serie[validos].astype(str).to_numpy()
    return resultado


def construir_atributos(df):
    """
    Construye atributos candidatos para el modelo de Financiera Solución.

    Solo construye los atributos cuyas columnas de origen están presentes
    (anio, p501, p505, p520). Los valores ausentes quedan como NaN para
    que los resuelva la imputación del pipeline.

    No incorpora variables utilizadas para construir el objetivo.
    """
    resultado = df.copy()

    # 1. Año de observación
    if 'anio' in resultado.columns:
        resultado['anio'] = pd.to_numeric(resultado['anio'], errors='coerce').astype(float)

    # 2. Condición laboral
    if 'p501' in resultado.columns:
        codigo = pd.to_numeric(resultado['p501'], errors='coerce')
        resultado['condicion_laboral'] = _como_texto(
            codigo.map({1: 'Trabajo', 2: 'No trabajo'})
        )

    if 'p505' in resultado.columns:
        codigo_ocupacion = pd.to_numeric(resultado['p505'], errors='coerce')
        validos = codigo_ocupacion.notna()

        # 3. Ocupación detallada
        ocupacion = pd.Series(np.nan, index=resultado.index, dtype=object)
        ocupacion[validos] = [str(int(valor)) for valor in codigo_ocupacion[validos]]
        resultado['ocupacion_detallada'] = ocupacion

        # 4. Grupo ocupacional CIOU-88: primer dígito del código;
        #    los códigos entre 11 y 24 se asignan al grupo 0
        codigos_especiales = codigo_ocupacion.between(11, 24)
        regulares = validos & ~codigos_especiales

        grupo = pd.Series(np.nan, index=resultado.index, dtype=object)
        grupo[codigos_especiales] = '0'
        grupo[regulares] = [str(int(valor))[0] for valor in codigo_ocupacion[regulares]]
        resultado['grupo_ocupacional'] = grupo

    if 'p520' in resultado.columns:
        # 5. Horas habituales de trabajo.
        # Los códigos 0 y 99 se consideran no válidos según la
        # revisión del diccionario realizada en el Avance 2.
        horas = pd.to_numeric(resultado['p520'], errors='coerce').astype(float)
        resultado['horas_habituales'] = horas.where(~horas.isin([0, 99]), np.nan)

        # 6. Indicador de ausencia de información sobre horas
        resultado['horas_no_informadas'] = resultado['horas_habituales'].isna().astype(float)

    return resultado


def construir_subgrupo_ocupacional(df):
    """
    Construye el subgrupo ocupacional utilizando los dos primeros
    dígitos del código P505.
    """
    resultado = df.copy()

    codigo = pd.to_numeric(resultado['p505'], errors='coerce')
    validos = codigo.notna()

    subgrupo = pd.Series(np.nan, index=resultado.index, dtype=object)
    subgrupo[validos] = [str(int(valor)).zfill(3)[:2] for valor in codigo[validos]]
    resultado['subgrupo_ocupacional'] = subgrupo

    return resultado


# ---------------------------------------------------------------------------
# Transformadores propios
# ---------------------------------------------------------------------------

class ConstruirAtributos(TransformerMixin, BaseEstimator):
    """
    Construye los atributos del modelo dentro del pipeline.

    Recibe el DataFrame crudo (anio, p501, p505, p520) y devuelve los
    atributos definidos en construir_atributos. En fit registra las
    columnas crudas con las que se entrenó; en transform exige esas mismas
    columnas, de modo que un cambio en los datos de entrada se detecta
    con un mensaje claro.
    """

    def __init__(self, columnas_crudas):
        self.columnas_crudas = columnas_crudas

    def fit(self, X, y=None):
        _comprobar_dataframe(X, self.columnas_crudas)
        self.columnas_entrada_ = list(self.columnas_crudas)
        return self

    def transform(self, X):
        _comprobar_dataframe(X, self.columnas_entrada_)
        return construir_atributos(X[self.columnas_entrada_])


class ImputarHorasPorGrupo(TransformerMixin, BaseEstimator):
    """
    Completa las horas habituales faltantes con la mediana de su grupo.

    En fit aprende, solo con los datos de entrenamiento, la mediana de
    horas de cada grupo ocupacional y la mediana general. En transform
    completa cada valor ausente con la mediana de su grupo; si el grupo no
    se vio en el entrenamiento o falta, usa la mediana general.

    Parámetros:
        columna_horas (str): columna con las horas habituales.
        columna_grupo (str): columna con el grupo ocupacional.
    """

    def __init__(self, columna_horas='horas_habituales', columna_grupo='grupo_ocupacional'):
        self.columna_horas = columna_horas
        self.columna_grupo = columna_grupo

    def fit(self, X, y=None):
        _comprobar_dataframe(X, [self.columna_horas, self.columna_grupo])

        con_horas = X[X[self.columna_horas].notna()]

        if con_horas.empty:
            raise ValueError(
                f"No hay valores de {self.columna_horas} para aprender las medianas."
            )

        self.mediana_general_ = float(con_horas[self.columna_horas].median())
        self.medianas_grupo_ = (
            con_horas.groupby(self.columna_grupo)[self.columna_horas]
            .median()
            .astype(float)
            .to_dict()
        )

        return self

    def transform(self, X):
        _comprobar_dataframe(X, [self.columna_horas, self.columna_grupo])

        resultado = X.copy()
        faltan = resultado[self.columna_horas].isna()

        imputadas = (
            resultado.loc[faltan, self.columna_grupo]
            .map(self.medianas_grupo_)
            .astype(float)
            .fillna(self.mediana_general_)
        )

        resultado.loc[faltan, self.columna_horas] = imputadas

        return resultado


class AgruparOcupacionesRaras(TransformerMixin, BaseEstimator):
    """
    Ocupación detallada con las ocupaciones poco frecuentes agrupadas.

    En fit aprende, solo con el entrenamiento, qué códigos de ocupación
    (P505) tienen al menos min_casos observaciones. En transform conserva
    esos códigos y reemplaza los demás, y los nunca vistos, por su gran
    grupo ocupacional (por ejemplo 'G9'). Así el modelo aprovecha el
    detalle de las ocupaciones frecuentes sin crear categorías con muy
    pocos casos.

    Parámetros:
        min_casos (int): observaciones mínimas para conservar un código.
        columna_detalle (str): columna con el código de ocupación.
        columna_grupo (str): columna con el gran grupo ocupacional.
        columna_salida (str): columna que se crea.
    """

    def __init__(self, min_casos=30, columna_detalle='ocupacion_detallada',
                 columna_grupo='grupo_ocupacional', columna_salida='ocupacion'):
        self.min_casos = min_casos
        self.columna_detalle = columna_detalle
        self.columna_grupo = columna_grupo
        self.columna_salida = columna_salida

    def fit(self, X, y=None):
        _comprobar_dataframe(X, [self.columna_detalle, self.columna_grupo])

        frecuencias = X[self.columna_detalle].value_counts(dropna=True)
        self.ocupaciones_frecuentes_ = sorted(frecuencias[frecuencias >= self.min_casos].index)

        return self

    def transform(self, X):
        _comprobar_dataframe(X, [self.columna_detalle, self.columna_grupo])

        resultado = X.copy()
        detalle = resultado[self.columna_detalle]
        grupo = resultado[self.columna_grupo]

        frecuente = detalle.isin(self.ocupaciones_frecuentes_)
        salida = pd.Series(np.nan, index=resultado.index, dtype=object)
        salida[frecuente] = detalle[frecuente]

        con_grupo = ~frecuente & grupo.notna()
        salida[con_grupo] = 'G' + grupo[con_grupo].astype(str)

        resultado[self.columna_salida] = salida

        return resultado


def _comprobar_dataframe(X, columnas):
    """Exige un DataFrame con las columnas indicadas."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Se esperaba un DataFrame de pandas con las columnas crudas.")

    faltantes = [columna for columna in columnas if columna not in X.columns]

    if faltantes:
        raise ValueError(f"Faltan columnas requeridas: {faltantes}")
