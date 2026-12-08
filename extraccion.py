"""
Extracción de las fuentes del proyecto Financiera Solución.

Fuentes:
    - ENAHO panel 2021-2025, módulo 500 (archivo propio del caso).
    - IPC nacional del INEI (archivo Excel publicado en la web).
    - Serie PM05217PA del BCRP (API pública, no requiere clave).

Las fuentes externas se conservan como instantáneas fechadas en
datos_web/ y datos_api/. El proceso lee siempre la instantánea indicada
en config.json; solo vuelve a consultar la fuente cuando se pide de forma
explícita (preparar.py --actualizar) o cuando la instantánea no existe.

Todas las funciones reciben las rutas por parámetro: el módulo no
contiene rutas propias ni variables globales.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ENAHO
# ---------------------------------------------------------------------------

def extraer_variables_sav(ruta_archivo, variables):
    """
    Extrae un conjunto específico de variables de un archivo SAV.

    Parámetros:
        ruta_archivo (str o Path): ubicación del archivo SAV.
        variables (list): nombres de las columnas que se desean extraer.

    Retorna:
        pandas.DataFrame: conjunto de datos con las variables seleccionadas.
    """
    # pyreadstat solo es necesario cuando se vuelve a leer el SAV
    import pyreadstat

    ruta = Path(ruta_archivo)

    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo SAV: {ruta}")

    _, metadata = pyreadstat.read_sav(str(ruta), metadataonly=True)

    variables_no_encontradas = [
        variable for variable in variables
        if variable not in metadata.column_names
    ]

    if variables_no_encontradas:
        raise ValueError(f"Variables inexistentes en el SAV: {variables_no_encontradas}")

    df = pyreadstat.read_sav(str(ruta), usecols=variables)[0]

    return df


def cargar_enaho(ruta_extraccion, variables, ruta_sav=None):
    """
    Devuelve la extracción de ENAHO con las variables indicadas.

    Si se indica ruta_sav, vuelve a leer el SAV original y sobrescribe la
    extracción guardada. En caso contrario, lee la extracción guardada.

    Parámetros:
        ruta_extraccion (str o Path): archivo Parquet con la extracción.
        variables (list): variables que debe contener la extracción.
        ruta_sav (str o Path, opcional): archivo SAV original.

    Retorna:
        pandas.DataFrame: una fila por persona del panel.
    """
    ruta_extraccion = Path(ruta_extraccion)

    if ruta_sav is not None:
        df = extraer_variables_sav(ruta_sav, variables)
        ruta_extraccion.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(ruta_extraccion, index=False)
        log.info("ENAHO extraída del SAV y guardada en %s", ruta_extraccion.name)
    else:
        if not ruta_extraccion.exists():
            raise FileNotFoundError(
                f"No se encontró la extracción de ENAHO: {ruta_extraccion}. "
                "Copie el SAV original en la ruta indicada en config.json "
                "(fuentes.enaho.sav) o ejecute preparar.py con --desde-sav <ruta del SAV>."
            )
        df = pd.read_parquet(ruta_extraccion)
        log.info("ENAHO leída de la extracción guardada: %s", ruta_extraccion.name)

    faltantes = [variable for variable in variables if variable not in df.columns]

    if faltantes:
        raise ValueError(f"Faltan variables en la extracción de ENAHO: {faltantes}")

    return df[variables]


# ---------------------------------------------------------------------------
# IPC del INEI (fuente web)
# ---------------------------------------------------------------------------

def descargar_ipc_inei(url, carpeta, timeout=60):
    """
    Descarga el Excel del IPC del INEI y lo guarda con la fecha de consulta.

    Retorna:
        pathlib.Path: archivo guardado (ipc_nacional_inei_AAAAMMDD.xlsx).
    """
    respuesta = requests.get(url, timeout=timeout)
    respuesta.raise_for_status()

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)

    fecha_consulta = datetime.now().strftime('%Y%m%d')
    ruta = carpeta / f'ipc_nacional_inei_{fecha_consulta}.xlsx'
    ruta.write_bytes(respuesta.content)

    log.info("IPC del INEI descargado: %s (%.1f KB)", ruta.name, ruta.stat().st_size / 1024)

    return ruta


def obtener_ipc_inei(url, instantanea, actualizar=False, timeout=60):
    """
    Devuelve la ruta del Excel del IPC que debe utilizarse.

    Lee la instantánea indicada; solo descarga una nueva si se pide
    actualizar o si la instantánea no existe.
    """
    instantanea = Path(instantanea)

    if instantanea.exists() and not actualizar:
        log.info("IPC del INEI leído de la instantánea: %s", instantanea.name)
        return instantanea

    if not actualizar:
        log.warning("No existe la instantánea %s: se descarga de nuevo", instantanea.name)

    ruta = descargar_ipc_inei(url, instantanea.parent, timeout=timeout)
    log.warning(
        "Se generó una instantánea nueva (%s). Para fijarla, actualice "
        "fuentes.ipc_inei.instantanea en config.json.", ruta.name
    )

    return ruta


# ---------------------------------------------------------------------------
# Serie del BCRP (API)
# ---------------------------------------------------------------------------

def _tabla_bcrp(datos_json, anio_inicio, anio_fin):
    """
    Convierte la respuesta original de la API del BCRP en una tabla
    anio-valor y comprueba que estén todos los años solicitados.
    """
    if "periods" not in datos_json or not datos_json["periods"]:
        raise ValueError("La respuesta del BCRP no contiene registros.")

    registros = []

    for registro in datos_json["periods"]:
        valor = registro["values"][0]

        try:
            valor = float(valor)
        except (TypeError, ValueError):
            valor = None

        registros.append({"anio": int(registro["name"]), "valor": valor})

    df = pd.DataFrame(registros).sort_values("anio").reset_index(drop=True)

    anios_obtenidos = set(df["anio"])
    anios_esperados = set(range(anio_inicio, anio_fin + 1))

    if anios_obtenidos != anios_esperados:
        raise ValueError(
            f"Periodo incompleto en la serie del BCRP. Esperados: {sorted(anios_esperados)}; "
            f"obtenidos: {sorted(anios_obtenidos)}"
        )

    if df["valor"].isna().any():
        raise ValueError("La serie del BCRP tiene años sin valor.")

    return df


def extraer_datos_bcrp(codigo_serie, anio_inicio, anio_fin, ruta_snapshot, timeout=30):
    """
    Consulta una serie anual del BCRP, valida el periodo y guarda
    una instantánea JSON fechada de la respuesta original.

    Parámetros:
        codigo_serie (str): código de la serie estadística del BCRP.
        anio_inicio (int): primer año solicitado.
        anio_fin (int): último año solicitado.
        ruta_snapshot (str o Path): carpeta donde se guarda el JSON.
        timeout (int): tiempo máximo de espera de la solicitud.

    Retorna:
        tuple: (DataFrame con las columnas anio y valor, ruta del JSON guardado).
    """
    if anio_inicio > anio_fin:
        raise ValueError("El año inicial no puede superar al año final.")

    carpeta = Path(ruta_snapshot)
    carpeta.mkdir(parents=True, exist_ok=True)

    # La API del BCRP devuelve el rango anual solicitado con un desfase
    # de una unidad en los parámetros del endpoint observado y probado.
    periodo_inicio = f"{anio_inicio + 1}-1"
    periodo_fin = f"{anio_fin + 1}-1"

    url = (
        "https://estadisticas.bcrp.gob.pe/estadisticas/series/api/"
        f"{codigo_serie}/json/{periodo_inicio}/{periodo_fin}/esp"
    )

    respuesta = requests.get(url, timeout=timeout)
    respuesta.raise_for_status()
    datos_json = respuesta.json()

    df = _tabla_bcrp(datos_json, anio_inicio, anio_fin)

    fecha_consulta = datetime.now()
    snapshot = {
        "fuente": "Banco Central de Reserva del Perú",
        "serie": codigo_serie,
        "nombre_serie": datos_json["config"]["series"][0]["name"],
        "fecha_consulta": fecha_consulta.isoformat(),
        "periodo_solicitado": f"{anio_inicio}-{anio_fin}",
        "url": url,
        "datos": datos_json
    }

    ruta_archivo = carpeta / f"bcrp_{codigo_serie}_{fecha_consulta.strftime('%Y%m%d')}.json"

    with open(ruta_archivo, "w", encoding="utf-8") as archivo:
        json.dump(snapshot, archivo, ensure_ascii=False, indent=4)

    log.info("Serie %s consultada en la API del BCRP: %s", codigo_serie, ruta_archivo.name)

    return df, ruta_archivo


def leer_instantanea_bcrp(ruta, anio_inicio, anio_fin):
    """
    Lee una instantánea JSON del BCRP guardada por extraer_datos_bcrp.

    Retorna:
        tuple: (DataFrame anio-valor, diccionario con los metadatos).
    """
    ruta = Path(ruta)

    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró la instantánea del BCRP: {ruta}")

    with open(ruta, "r", encoding="utf-8") as archivo:
        snapshot = json.load(archivo)

    df = _tabla_bcrp(snapshot["datos"], anio_inicio, anio_fin)

    metadatos = {
        clave: snapshot.get(clave)
        for clave in ["fuente", "serie", "nombre_serie", "fecha_consulta"]
    }

    return df, metadatos


def obtener_datos_bcrp(codigo_serie, anio_inicio, anio_fin, instantanea,
                       actualizar=False, timeout=30):
    """
    Devuelve la serie del BCRP desde su instantánea.

    Solo consulta la API si se pide actualizar o si la instantánea no existe.

    Retorna:
        tuple: (DataFrame anio-valor, ruta de la instantánea utilizada).
    """
    instantanea = Path(instantanea)

    if instantanea.exists() and not actualizar:
        df, metadatos = leer_instantanea_bcrp(instantanea, anio_inicio, anio_fin)
        log.info(
            "Serie %s leída de la instantánea %s (consulta del %s)",
            codigo_serie, instantanea.name, str(metadatos["fecha_consulta"])[:10]
        )
        return df, instantanea

    if not actualizar:
        log.warning("No existe la instantánea %s: se consulta la API", instantanea.name)

    df, ruta = extraer_datos_bcrp(
        codigo_serie, anio_inicio, anio_fin, instantanea.parent, timeout=timeout
    )
    log.warning(
        "Se generó una instantánea nueva (%s). Para fijarla, actualice "
        "fuentes.bcrp.instantanea en config.json.", ruta.name
    )

    return df, ruta
