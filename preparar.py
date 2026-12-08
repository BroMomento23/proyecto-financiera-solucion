"""
preparar.py — proceso completo de Financiera Solución.

Extracción -> integración -> preparación -> validación -> modelo guardado.

Uso:
    python preparar.py --config config.json
    python preparar.py --config config.json --actualizar      # vuelve a consultar INEI y BCRP
    python preparar.py --config config.json --desde-sav RUTA   # vuelve a leer el SAV de ENAHO

Produce (en salida/ y modelos/):
    dataset_integrado.parquet, contraste_ipc_bcrp.csv, metricas.json,
    diccionario_atributos.csv, revision_fuga.csv, preparar.log y el
    pipeline entrenado en modelos/.
"""

import argparse
import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from atributos import tabla_diccionario_atributos, tabla_revision_fuga
from extraccion import cargar_enaho, obtener_datos_bcrp, obtener_ipc_inei
from integracion import (
    calcular_ingresos_reales,
    calcular_ipc_anual,
    construir_poblacion_analitica,
    contrastar_ipc_bcrp,
    convertir_formato_longitudinal,
    integrar_ipc,
)
from preparacion import (
    crear_linea_base,
    crear_pipeline_desde_config,
    evaluar_prueba,
    evaluar_validacion_cruzada,
    separar_entrenamiento_prueba,
)

log = logging.getLogger("preparar")

CLAVES_CONFIG = ['proyecto', 'carpetas', 'fuentes', 'columnas', 'modelo', 'controles']


# ---------------------------------------------------------------------------
# Utilidades compartidas con informe.py
# ---------------------------------------------------------------------------

def leer_config(ruta):
    """
    Lee config.json y resuelve sus rutas respecto de la carpeta del archivo.

    Retorna:
        dict: configuración con la clave adicional 'raiz' (pathlib.Path).
    """
    ruta = Path(ruta)

    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {ruta}")

    with open(ruta, 'r', encoding='utf-8') as archivo:
        cfg = json.load(archivo)

    faltan = [clave for clave in CLAVES_CONFIG if clave not in cfg]

    if faltan:
        raise KeyError(f"Faltan secciones en {ruta.name}: {faltan}")

    cfg['raiz'] = ruta.resolve().parent

    return cfg


def ruta_proyecto(cfg, relativa):
    """Ruta absoluta de un archivo indicado en config.json."""
    return cfg['raiz'] / relativa


def configurar_log(carpeta, nombre, nivel='INFO'):
    """
    Registro en pantalla y en carpeta/<nombre>.log, con fecha y nivel.

    force=True reemplaza cualquier configuración previa (por ejemplo, la de Colab).
    """
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, nivel),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(carpeta / f"{nombre}.log", mode='a', encoding='utf-8')
        ],
        force=True
    )

    return logging.getLogger(nombre)


def crear_carpetas(cfg):
    """
    Crea todas las carpetas de trabajo indicadas en config.json.

    Si una carpeta ya existe, no se toca. Así el proceso funciona igual en
    una copia nueva del proyecto, aunque alguna carpeta vacía no se haya
    copiado (por ejemplo, al clonar desde GitHub).

    Retorna:
        list: carpetas que se crearon en esta ejecución.
    """
    creadas = []

    for relativa in cfg['carpetas'].values():
        carpeta = ruta_proyecto(cfg, relativa)

        if not carpeta.exists():
            carpeta.mkdir(parents=True)
            creadas.append(relativa)

    return creadas


def verificar_control(nombre, valor, controles, tolerancia=0.01):
    """
    Compara una cifra con su valor de control de config.json.

    Si el control existe y no cuadra, detiene el proceso. Si no existe,
    deja una advertencia en el log y continúa.
    """
    if nombre not in controles:
        log.warning("Sin cifra de control para %s: valor obtenido %s", nombre, valor)
        return

    esperado = controles[nombre]

    if abs(float(valor) - float(esperado)) > tolerancia:
        raise ValueError(
            f"La cifra de control '{nombre}' no cuadra: se esperaba {esperado} y se obtuvo {valor}. "
            "Si los datos o las reglas cambiaron a propósito, actualice controles en config.json."
        )

    log.info("Control %s: %s (cuadra)", nombre, valor)


# ---------------------------------------------------------------------------
# Proceso
# ---------------------------------------------------------------------------

def leer_argumentos(argumentos=None):
    parser = argparse.ArgumentParser(
        description="Prepara los datos de Financiera Solución y entrena el pipeline de clasificación."
    )
    parser.add_argument("--config", default="config.json",
                        help="archivo de configuración (por defecto: config.json)")
    parser.add_argument("--actualizar", action="store_true",
                        help="vuelve a consultar el IPC del INEI y la API del BCRP y guarda instantáneas nuevas")
    parser.add_argument("--desde-sav", metavar="RUTA", default=None,
                        help="vuelve a extraer las variables de ENAHO desde el archivo SAV indicado")
    parser.add_argument("--nivel-log", default="INFO", choices=["DEBUG", "INFO", "WARNING"],
                        help="detalle del registro (por defecto: INFO)")

    return parser.parse_args(argumentos)


def ejecutar(cfg, actualizar=False, desde_sav=None):
    """Ejecuta el proceso completo con la configuración indicada."""
    proyecto = cfg['proyecto']
    fuentes = cfg['fuentes']
    columnas = cfg['columnas']
    controles = cfg['controles']
    anio_inicio, anio_fin = proyecto['periodo']
    salida = ruta_proyecto(cfg, cfg['carpetas']['salida'])

    # 1. Extracción: ENAHO (archivo propio). Si falta la extracción pero
    #    el SAV está en la ruta de config.json, se extrae automáticamente.
    ruta_extraccion = ruta_proyecto(cfg, fuentes['enaho']['extraccion'])
    ruta_sav_config = ruta_proyecto(cfg, fuentes['enaho']['sav'])

    if desde_sav is None and not ruta_extraccion.exists() and ruta_sav_config.exists():
        log.warning("No existe %s: se extrae automáticamente desde %s",
                    fuentes['enaho']['extraccion'], fuentes['enaho']['sav'])
        desde_sav = ruta_sav_config

    enaho = cargar_enaho(
        ruta_extraccion,
        fuentes['enaho']['variables'],
        ruta_sav=desde_sav
    )
    log.info("ENAHO cargada: %d filas, %d columnas", *enaho.shape)
    verificar_control('filas_enaho', len(enaho), controles)

    # 2. Extracción: IPC del INEI (web) y factores de actualización
    ruta_ipc = obtener_ipc_inei(
        fuentes['ipc_inei']['url'],
        ruta_proyecto(cfg, fuentes['ipc_inei']['instantanea']),
        actualizar=actualizar
    )
    tabla_ipc = calcular_ipc_anual(
        ruta_ipc,
        anio_base=proyecto['anio_base_ipc'],
        anio_inicio=anio_inicio,
        hoja=fuentes['ipc_inei']['hoja'],
        fila_encabezado=fuentes['ipc_inei']['fila_encabezado']
    )
    for _, fila in tabla_ipc.iterrows():
        log.info("IPC %d: promedio %.4f, factor %.6f",
                 fila['Año'], fila['IPC_promedio_anual'], fila['factor_actualizacion'])

    # 3. Extracción: serie del BCRP (API) y contraste validado con el INEI
    df_bcrp, ruta_bcrp = obtener_datos_bcrp(
        fuentes['bcrp']['serie'], anio_inicio, anio_fin,
        ruta_proyecto(cfg, fuentes['bcrp']['instantanea']),
        actualizar=actualizar
    )
    contraste = contrastar_ipc_bcrp(tabla_ipc, df_bcrp, fuentes['bcrp']['tolerancia_pp'])
    contraste.to_csv(salida / 'contraste_ipc_bcrp.csv', index=False)
    log.info("Contraste INEI-BCRP: %d años unidos, diferencia máxima %.3f pp",
             len(contraste), contraste['diferencia_pp'].abs().max())

    # 4. Integración: formato longitudinal y factores del IPC
    longitudinal = convertir_formato_longitudinal(enaho, anio_inicio, anio_fin)
    verificar_control('filas_longitudinal', len(longitudinal), controles)

    integrado = integrar_ipc(longitudinal, tabla_ipc, columna_anio='anio')
    log.info("Unión con el IPC validada: %d filas, ninguna sin factor", len(integrado))

    # 5. Limpieza: ingresos mensuales reales y población analítica
    integrado = calcular_ingresos_reales(integrado, cfg.get('frecuencias_pago'))
    poblacion = construir_poblacion_analitica(integrado, proyecto['umbral_ingreso'])

    verificar_control('filas_poblacion', len(poblacion), controles)
    verificar_control('alcanzan_umbral', int(poblacion[columnas['objetivo']].sum()), controles)
    verificar_control('ingreso_nominal_total',
                      round(float(poblacion['ingreso_mensual_estimado'].sum()), 2), controles)

    poblacion.to_parquet(salida / 'dataset_integrado.parquet', index=False)
    log.info("Dataset integrado guardado: %d filas en salida/dataset_integrado.parquet", len(poblacion))

    # 6. Preparación: separación temporal sin personas compartidas
    entrenamiento, prueba, compartidas = separar_entrenamiento_prueba(
        poblacion, proyecto['anio_prueba'], columna_id=columnas['identificador']
    )
    log.info("Personas presentes en %d retiradas del entrenamiento: %d",
             proyecto['anio_prueba'], compartidas)
    verificar_control('filas_entrenamiento', len(entrenamiento), controles)
    verificar_control('filas_prueba', len(prueba), controles)

    X_train = entrenamiento[columnas['crudas']]
    y_train = entrenamiento[columnas['objetivo']]
    grupos = entrenamiento[columnas['identificador']]
    X_test = prueba[columnas['crudas']]
    y_test = prueba[columnas['objetivo']]

    # 7. Validación cruzada del pipeline frente a la línea base
    pipeline = crear_pipeline_desde_config(cfg)
    validacion = evaluar_validacion_cruzada(
        {'linea_base': crear_linea_base(columnas['crudas']), 'modelo': pipeline},
        X_train, y_train, grupos,
        n_particiones=cfg['modelo']['particiones']
    )
    tabla_cv = validacion.pivot(index='metrica', columns='modelo', values='promedio')

    for metrica, fila in tabla_cv.iterrows():
        log.info("Validación cruzada %-9s | línea base %.4f | modelo %.4f",
                 metrica, fila['linea_base'], fila['modelo'])

    if tabla_cv.loc['roc_auc', 'modelo'] <= tabla_cv.loc['roc_auc', 'linea_base']:
        log.warning("El modelo no supera a la línea base en ROC-AUC")

    # 8. Entrenamiento final y evaluación única sobre el año de prueba
    pipeline.fit(X_train, y_train)
    metricas_prueba = evaluar_prueba(pipeline, X_test, y_test)
    log.info("Prueba %d: accuracy %.4f, recall %.4f, ROC-AUC %.4f (%d observaciones)",
             proyecto['anio_prueba'], metricas_prueba['accuracy'], metricas_prueba['recall'],
             metricas_prueba['roc_auc'], metricas_prueba['observaciones'])

    # 9. Guardar el pipeline y comprobar que se recupera igual
    ruta_modelo = ruta_proyecto(cfg, cfg['modelo']['archivo'])
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ruta_modelo)

    muestra = X_train.head(1000)
    recuperado = joblib.load(ruta_modelo)

    if not np.array_equal(pipeline.predict(muestra), recuperado.predict(muestra)):
        raise RuntimeError("El pipeline guardado no reproduce las predicciones del original.")

    log.info("Pipeline guardado en %s y verificado al recargarlo", cfg['modelo']['archivo'])

    # 10. Documentación de atributos y métricas
    tabla_diccionario_atributos().to_csv(salida / 'diccionario_atributos.csv',
                                         index=False, encoding='utf-8-sig')
    tabla_revision_fuga().to_csv(salida / 'revision_fuga.csv', index=False, encoding='utf-8-sig')

    metricas = {
        'fecha_ejecucion': datetime.now().isoformat(timespec='seconds'),
        'anio_prueba': proyecto['anio_prueba'],
        'columnas_modelo': {k: columnas[k] for k in ['crudas', 'numericas', 'categoricas']},
        'cifras_control': {
            'filas_enaho': len(enaho),
            'filas_longitudinal': len(longitudinal),
            'filas_poblacion': len(poblacion),
            'alcanzan_umbral': int(poblacion[columnas['objetivo']].sum()),
            'ingreso_nominal_total': round(float(poblacion['ingreso_mensual_estimado'].sum()), 2),
            'filas_entrenamiento': len(entrenamiento),
            'filas_prueba': len(prueba),
            'personas_compartidas_retiradas': compartidas
        },
        'validacion_cruzada': validacion.to_dict(orient='records'),
        'prueba': metricas_prueba,
        'fuentes': {
            'ipc_inei': ruta_ipc.name,
            'bcrp': Path(ruta_bcrp).name
        },
        'versiones': {
            'python': platform.python_version(),
            'pandas': pd.__version__,
            'scikit-learn': sklearn.__version__
        }
    }

    with open(salida / 'metricas.json', 'w', encoding='utf-8') as archivo:
        json.dump(metricas, archivo, ensure_ascii=False, indent=4)

    log.info("Métricas guardadas en salida/metricas.json")

    return metricas


def main(argumentos=None):
    args = leer_argumentos(argumentos)

    try:
        cfg = leer_config(args.config)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
        print(f"ERROR de configuración: {error}", file=sys.stderr)
        sys.exit(1)

    # Primero las carpetas, para que el log pueda escribirse en salida/
    creadas = crear_carpetas(cfg)
    configurar_log(ruta_proyecto(cfg, cfg['carpetas']['salida']), 'preparar', args.nivel_log)

    log.info("Inicio del proceso con %s", Path(args.config).name)

    try:
        if creadas:
            log.info("Carpetas creadas: %s", ', '.join(creadas))
        else:
            log.info("Carpetas de trabajo verificadas: %s", ', '.join(cfg['carpetas'].values()))

        ejecutar(cfg, actualizar=args.actualizar, desde_sav=args.desde_sav)
    except Exception as error:
        log.exception("El proceso se detuvo: %s", error)
        sys.exit(1)

    log.info("Proceso terminado")


if __name__ == "__main__":
    main()
