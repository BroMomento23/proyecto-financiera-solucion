"""
informe.py — hallazgos e informe automático de Financiera Solución.

Uso:
    python informe.py --mes 2025                 # IA (Gemini) con verificación de cifras
    python informe.py --mes 2025 --sin-ia        # solo plantillas
    python informe.py --mes 2025 --config config.json

--mes recibe el periodo que se informa. ENAHO es anual, por lo que el
periodo es un año (AAAA) y se compara con el año anterior.

Requiere haber ejecutado antes preparar.py. Produce en salida/:
    informe_<periodo>.md, hallazgos_<periodo>.csv, respuesta_ia_<periodo>.json,
    grafico_evolucion_<periodo>.png, grafico_grupos_<periodo>.png e informe.log.

La clave de Gemini se lee de la variable de entorno indicada en
config.json (GEMINI_API_KEY). Si no está o la respuesta no pasa la
verificación, el informe se genera igual con plantillas.
"""

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # un script no abre ventanas: guarda los gráficos
import matplotlib.pyplot as plt
import pandas as pd

from atributos import construir_atributos
from insights import (
    GRUPOS_OCUPACIONALES,
    calcular_hallazgos,
    contribucion_por_grupo,
    frase_hallazgo,
    generar_resumen,
    priorizar_hallazgos,
    redactar_gemini,
    resumen_anual,
    tabla_por_grupo,
)
from preparar import configurar_log, crear_carpetas, leer_config, ruta_proyecto

log = logging.getLogger("informe")


def leer_argumentos(argumentos=None):
    parser = argparse.ArgumentParser(
        description="Genera el informe automático de Financiera Solución para un periodo."
    )
    parser.add_argument("--mes", required=True,
                        help="periodo a informar; ENAHO es anual, por lo que es un año AAAA (ej. 2025)")
    parser.add_argument("--config", default="config.json",
                        help="archivo de configuración (por defecto: config.json)")
    parser.add_argument("--sin-ia", action="store_true",
                        help="redacta el resumen solo con plantillas, sin llamar al modelo")
    parser.add_argument("--nivel-log", default="INFO", choices=["DEBUG", "INFO", "WARNING"],
                        help="detalle del registro (por defecto: INFO)")

    return parser.parse_args(argumentos)


def validar_periodo(texto, periodo_datos):
    """
    Comprueba que el periodo sea un año con datos y con año anterior.

    Retorna:
        int: el año.
    """
    if not re.fullmatch(r"\d{4}", str(texto)):
        raise ValueError(f"--mes debe ser un año con formato AAAA (ej. 2025); se recibió '{texto}'.")

    anio = int(texto)
    inicio, fin = periodo_datos

    if not inicio < anio <= fin:
        raise ValueError(
            f"--mes {anio} fuera de rango: los datos cubren {inicio}-{fin} y el informe "
            f"necesita el año anterior, así que el periodo debe estar entre {inicio + 1} y {fin}."
        )

    return anio


def _miles(valor):
    """Entero con espacio como separador de miles (1 500)."""
    return f'{valor:,.0f}'.replace(',', ' ')


def tabla_markdown(df, formatos=None):
    """Tabla en formato Markdown sin depender de librerías adicionales."""
    formatos = formatos or {}
    encabezado = '| ' + ' | '.join(str(c) for c in df.columns) + ' |'
    separador = '|' + '|'.join('---' for _ in df.columns) + '|'
    filas = []

    for _, fila in df.iterrows():
        celdas = []
        for columna in df.columns:
            valor = fila[columna]
            formato = formatos.get(columna)
            celdas.append(formato.format(valor) if formato and pd.notna(valor) else str(valor))
        filas.append('| ' + ' | '.join(celdas) + ' |')

    return '\n'.join([encabezado, separador] + filas)


def graficar(df, periodo, umbral, salida):
    """Guarda los dos gráficos del informe y devuelve sus nombres."""
    anual = resumen_anual(df[df['anio'] <= periodo])

    fig, eje = plt.subplots(figsize=(7, 3.6))
    eje.plot(anual['anio'], anual['porcentaje_umbral'], marker='o', color='#1f4e79')
    for _, fila in anual.iterrows():
        eje.annotate(f"{fila['porcentaje_umbral']:.1f} %", (fila['anio'], fila['porcentaje_umbral']),
                     textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9)
    eje.set_xticks(anual['anio'])
    eje.set_ylabel('% de personas')
    eje.set_title(f'Personas con ingreso mensual ≥ S/ {_miles(umbral)} (soles de 2025)')
    eje.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    evolucion = f'grafico_evolucion_{periodo}.png'
    fig.savefig(salida / evolucion, dpi=150)
    plt.close(fig)

    actual = tabla_por_grupo(df, periodo).set_index('grupo')
    anterior = tabla_por_grupo(df, periodo - 1).set_index('grupo')
    grupos = actual.sort_values('porcentaje_umbral').index

    fig, eje = plt.subplots(figsize=(7, 4.2))
    posiciones = range(len(grupos))
    eje.barh([p + 0.2 for p in posiciones], anterior.reindex(grupos)['porcentaje_umbral'],
             height=0.4, color='#b4c7dc', label=str(periodo - 1))
    eje.barh([p - 0.2 for p in posiciones], actual.loc[grupos, 'porcentaje_umbral'],
             height=0.4, color='#1f4e79', label=str(periodo))
    eje.set_yticks(list(posiciones))
    eje.set_yticklabels([GRUPOS_OCUPACIONALES.get(g, g) for g in grupos], fontsize=8)
    eje.set_xlabel(f'% que alcanza S/ {_miles(umbral)}')
    eje.set_title('Alcanzan el umbral, por grupo ocupacional')
    eje.legend(frameon=False)
    eje.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    grupos_png = f'grafico_grupos_{periodo}.png'
    fig.savefig(salida / grupos_png, dpi=150)
    plt.close(fig)

    return evolucion, grupos_png


def fechas_fuentes(cfg):
    """Fecha de consulta de cada instantánea externa."""
    fuentes = cfg['fuentes']
    ruta_bcrp = ruta_proyecto(cfg, fuentes['bcrp']['instantanea'])

    fecha_bcrp = 'sin dato'
    if ruta_bcrp.exists():
        with open(ruta_bcrp, 'r', encoding='utf-8') as archivo:
            fecha_bcrp = str(json.load(archivo).get('fecha_consulta', 'sin dato'))[:10]

    return {
        'ipc_inei': fuentes['ipc_inei'].get('fecha_consulta', 'sin dato'),
        'bcrp': fecha_bcrp
    }


def escribir_informe(cfg, periodo, hallazgos, resumen, metricas, df, graficos, salida):
    """Escribe el informe en Markdown y devuelve su ruta."""
    umbral = cfg['proyecto']['umbral_ingreso']
    base = periodo - 1
    fechas = fechas_fuentes(cfg)

    if resumen['fuente'] == 'ia':
        nota = (f"*Resumen redactado por {cfg['ia']['proveedor']} ({cfg['ia']['modelo']}) y "
                f"verificado en el código: todas sus cifras están en la tabla de hallazgos.*")
    else:
        nota = f"*Resumen redactado con plantillas. Motivo: {resumen['motivo']}.*"

    tabla_hallazgos = pd.DataFrame([
        {
            'N.º': i,
            'Tipo': h['tipo'],
            'Hallazgo': frase_hallazgo(h, periodo),
            'Relevancia': h['relevancia']
        }
        for i, h in enumerate(hallazgos, start=1)
    ])

    grupos = tabla_por_grupo(df, periodo).merge(
        tabla_por_grupo(df, base)[['grupo', 'porcentaje_umbral']],
        on='grupo', how='left', suffixes=('', '_base'), validate='one_to_one'
    )
    grupos['variacion_pp'] = grupos['porcentaje_umbral'] - grupos['porcentaje_umbral_base']
    grupos = grupos.sort_values('porcentaje_umbral', ascending=False)[
        ['grupo', 'nombre', 'observaciones', 'peso', 'porcentaje_umbral_base',
         'porcentaje_umbral', 'variacion_pp']
    ].rename(columns={
        'grupo': 'Grupo', 'nombre': 'Ocupación', 'observaciones': 'Obs.',
        'peso': '% del total', 'porcentaje_umbral_base': f'% ≥ umbral {base}',
        'porcentaje_umbral': f'% ≥ umbral {periodo}', 'variacion_pp': 'Variación (pp)'
    })

    validacion = pd.DataFrame(metricas['validacion_cruzada'])
    cv = validacion.pivot(index='metrica', columns='modelo', values='promedio').reset_index()
    prueba = metricas['prueba']
    cv['prueba'] = cv['metrica'].map(prueba)
    cv = cv[['metrica', 'linea_base', 'modelo', 'prueba']].rename(columns={
        'metrica': 'Métrica', 'linea_base': 'Línea base (VC)', 'modelo': 'Modelo (VC)',
        'prueba': f'Modelo, prueba {cfg["proyecto"]["anio_prueba"]}'
    })

    texto = f"""# Informe automático — Financiera Solución, {periodo}

Ingresos laborales en la ENAHO: {periodo} frente a {base}. Generado el {datetime.now():%Y-%m-%d %H:%M}.

## Resumen

{resumen['resumen']}

**Recomendación:** {resumen['recomendacion']}

{nota}

## Hallazgos priorizados

El titular es la variación frente al año anterior; los demás se ordenan por relevancia
(magnitud de la variación en puntos o porcentaje).

{tabla_markdown(tabla_hallazgos, {'Relevancia': '{:.2f}'})}

## Evolución

![Evolución]({graficos[0]})

## Por grupo ocupacional

![Grupos]({graficos[1]})

{tabla_markdown(grupos, {'% del total': '{:.2f}', f'% ≥ umbral {base}': '{:.2f}', f'% ≥ umbral {periodo}': '{:.2f}', 'Variación (pp)': '{:+.2f}'})}

## Modelo de clasificación

Validación cruzada agrupada por persona (VC) con los años anteriores a
{cfg['proyecto']['anio_prueba']}, frente a una línea base que predice siempre la clase más
frecuente, y evaluación única sobre {cfg['proyecto']['anio_prueba']}.

{tabla_markdown(cv, {'Línea base (VC)': '{:.4f}', 'Modelo (VC)': '{:.4f}', f'Modelo, prueba {cfg["proyecto"]["anio_prueba"]}': '{:.4f}'})}

## Fuentes

- {cfg['fuentes']['enaho']['nombre']}: microdatos del INEI.
- {cfg['fuentes']['ipc_inei']['nombre']}: instantánea `{Path(cfg['fuentes']['ipc_inei']['instantanea']).name}`, consulta del {fechas['ipc_inei']}.
- {cfg['fuentes']['bcrp']['nombre']}: instantánea `{Path(cfg['fuentes']['bcrp']['instantanea']).name}`, consulta del {fechas['bcrp']}.

## Limitaciones

- El umbral de S/ {_miles(umbral)} es una decisión analítica del equipo, no un criterio de aprobación crediticia.
- La conversión de la frecuencia de pago a ingreso mensual es aproximada.
- Las cifras son de la muestra con ingreso declarado y no usan factores de expansión: no representan a toda la población del Perú.
- La relación entre ocupación e ingreso no es causal.
"""

    ruta = salida / f'informe_{periodo}.md'
    ruta.write_text(texto, encoding='utf-8')

    return ruta


def preparar_redaccion(cfg, sin_ia):
    """
    Devuelve la función que redacta con la IA y el motivo si no se usa.

    Retorna:
        tuple: (función prompt -> texto o None, motivo cuando es None).
    """
    if sin_ia:
        log.info("Opción --sin-ia: el resumen se redacta con plantillas")
        return None, 'Se pidió --sin-ia'

    variable = cfg['ia']['variable_entorno']
    clave = os.environ.get(variable)

    if not clave:
        log.warning("No está definida la variable de entorno %s: se usan plantillas", variable)
        return None, f'No está definida la variable de entorno {variable}'

    modelo = cfg['ia']['modelo']
    timeout = cfg['ia']['timeout_s']

    def redactar(prompt):
        return redactar_gemini(prompt, modelo, clave, timeout_s=timeout)

    log.info("Redacción con %s, modelo %s", cfg['ia']['proveedor'], modelo)

    return redactar, None


def ejecutar(cfg, periodo, sin_ia=False):
    """Genera el informe del periodo."""
    salida = ruta_proyecto(cfg, cfg['carpetas']['salida'])
    umbral = cfg['proyecto']['umbral_ingreso']

    ruta_dataset = salida / 'dataset_integrado.parquet'
    ruta_metricas = salida / 'metricas.json'

    for ruta in (ruta_dataset, ruta_metricas, salida / 'contraste_ipc_bcrp.csv'):
        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe {ruta.name}. Ejecute primero: python preparar.py --config config.json"
            )

    df = construir_atributos(pd.read_parquet(ruta_dataset))
    contraste = pd.read_csv(salida / 'contraste_ipc_bcrp.csv')

    with open(ruta_metricas, 'r', encoding='utf-8') as archivo:
        metricas = json.load(archivo)

    log.info("Dataset integrado leído: %d filas; periodo %d frente a %d", len(df), periodo, periodo - 1)

    # Hallazgos calculados en el código
    hallazgos = calcular_hallazgos(df, periodo, umbral, metricas, contraste)

    # Verificación: los aportes por grupo suman el cambio del titular
    aportes = contribucion_por_grupo(df, periodo, periodo - 1)['aporte_pp'].sum()
    titular = next(h for h in hallazgos if h['id'] == 'proporcion_umbral')

    if abs(aportes - titular['variacion']) > 0.01:
        raise ValueError(
            f"Los aportes por grupo ({aportes:.4f} pp) no suman el cambio total "
            f"({titular['variacion']:.4f} pp)."
        )

    log.info("Control: los aportes por grupo suman el cambio total (%.2f pp)", titular['variacion'])

    priorizados = priorizar_hallazgos(
        hallazgos,
        maximo=cfg['informe']['maximo_hallazgos'],
        umbral_relevancia=cfg['informe']['umbral_relevancia']
    )
    log.info("Hallazgos: %d calculados, %d en el informe", len(hallazgos), len(priorizados))

    pd.DataFrame(hallazgos).to_csv(salida / f'hallazgos_{periodo}.csv', index=False, encoding='utf-8-sig')

    # IA como componente: redacta; el código verifica
    redactar, motivo = preparar_redaccion(cfg, sin_ia)
    resumen = generar_resumen(
        priorizados, periodo, umbral,
        redactar=redactar,
        reintentos=cfg['ia']['reintentos'],
        motivo_sin_ia=motivo
    )

    registro_ia = {
        'periodo': periodo,
        'fecha': datetime.now().isoformat(timespec='seconds'),
        'proveedor': cfg['ia']['proveedor'],
        'modelo': cfg['ia']['modelo'],
        **resumen
    }

    with open(salida / f'respuesta_ia_{periodo}.json', 'w', encoding='utf-8') as archivo:
        json.dump(registro_ia, archivo, ensure_ascii=False, indent=4)

    log.info("Resumen: %s (%s)", resumen['fuente'], resumen['motivo'])

    graficos = graficar(df, periodo, umbral, salida)
    ruta_informe = escribir_informe(cfg, periodo, priorizados, resumen, metricas, df, graficos, salida)
    log.info("Informe guardado en salida/%s", ruta_informe.name)

    return ruta_informe


def main(argumentos=None):
    args = leer_argumentos(argumentos)

    try:
        cfg = leer_config(args.config)
        periodo = validar_periodo(args.mes, cfg['proyecto']['periodo'])
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    creadas = crear_carpetas(cfg)
    configurar_log(ruta_proyecto(cfg, cfg['carpetas']['salida']), 'informe', args.nivel_log)
    log.info("Inicio del informe del periodo %d", periodo)

    if creadas:
        log.info("Carpetas creadas: %s", ', '.join(creadas))

    try:
        ejecutar(cfg, periodo, sin_ia=args.sin_ia)
    except Exception as error:
        log.exception("El informe se detuvo: %s", error)
        sys.exit(1)

    log.info("Informe terminado")


if __name__ == "__main__":
    main()
