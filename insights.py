"""
Cálculo de hallazgos y uso verificado de la IA en el informe automático.

El código calcula y verifica; el modelo de lenguaje solo redacta.

    1. calcular_hallazgos: hallazgos agregados del periodo, cada uno con su
       cifra, su comparación (año anterior o línea base) y su relevancia.
    2. priorizar_hallazgos: el titular primero y luego los más relevantes.
    3. construir_prompt: prompt en cinco partes (rol, contexto, datos,
       instrucciones y formato) con los hallazgos ya calculados. Nunca se
       envían microdatos ni identificadores.
    4. generar_resumen: pide la redacción, lee el JSON, comprueba que cada
       cifra citada exista en los hallazgos y, si algo falla, usa plantillas.
"""

import json
import logging
import re

import pandas as pd

log = logging.getLogger(__name__)

VERSION_PROMPT = 'v1'

# Grandes grupos de ocupación (primer dígito de P505). Constante de dominio.
GRUPOS_OCUPACIONALES = {
    '0': 'Fuerzas armadas y policiales',
    '1': 'Directivos y gerentes',
    '2': 'Profesionales científicos e intelectuales',
    '3': 'Técnicos de nivel medio',
    '4': 'Empleados de oficina',
    '5': 'Trabajadores de servicios y vendedores',
    '6': 'Agricultores y trabajadores agropecuarios calificados',
    '7': 'Operarios y artesanos',
    '8': 'Operadores de máquinas e instalaciones',
    '9': 'Trabajadores no calificados',
}

CLAVES_RESPUESTA = {'resumen', 'cifras_usadas', 'recomendacion'}


# ---------------------------------------------------------------------------
# Tablas de apoyo
# ---------------------------------------------------------------------------

def resumen_anual(df, columna_objetivo='ingreso_superior_umbral',
                  columna_ingreso='ingreso_mensual_2025'):
    """
    Observaciones, porcentaje que alcanza el umbral e ingreso mediano por año.
    """
    tabla = (
        df.groupby('anio')
        .agg(
            observaciones=(columna_objetivo, 'size'),
            alcanzan_umbral=(columna_objetivo, 'sum'),
            ingreso_mediano=(columna_ingreso, 'median')
        )
        .reset_index()
    )

    tabla['porcentaje_umbral'] = tabla['alcanzan_umbral'] / tabla['observaciones'] * 100

    return tabla


def tabla_por_grupo(df, anio, columna_grupo='grupo_ocupacional',
                    columna_objetivo='ingreso_superior_umbral'):
    """
    Por grupo ocupacional: observaciones, peso en el total y porcentaje
    que alcanza el umbral en el año indicado.
    """
    datos = df[df['anio'] == anio]

    tabla = (
        datos.groupby(columna_grupo)
        .agg(
            observaciones=(columna_objetivo, 'size'),
            alcanzan_umbral=(columna_objetivo, 'sum')
        )
        .reset_index()
        .rename(columns={columna_grupo: 'grupo'})
    )

    tabla['peso'] = tabla['observaciones'] / len(datos) * 100
    tabla['porcentaje_umbral'] = tabla['alcanzan_umbral'] / tabla['observaciones'] * 100
    tabla['nombre'] = tabla['grupo'].map(GRUPOS_OCUPACIONALES).fillna('Sin clasificar')

    return tabla


def contribucion_por_grupo(df, anio_actual, anio_base, columna_grupo='grupo_ocupacional',
                           columna_objetivo='ingreso_superior_umbral'):
    """
    Cuánto aporta cada grupo al cambio del porcentaje total que alcanza el umbral.

    El aporte de un grupo es la diferencia, entre ambos años, de las
    personas del grupo que alcanzan el umbral divididas entre el total del
    año. Los aportes suman exactamente el cambio total en puntos porcentuales.
    """
    filas = []

    for anio in (anio_base, anio_actual):
        datos = df[df['anio'] == anio]
        positivos = datos.groupby(columna_grupo)[columna_objetivo].sum() / len(datos) * 100
        filas.append(positivos.rename(anio))

    tabla = pd.concat(filas, axis=1).fillna(0.0)
    tabla['aporte_pp'] = tabla[anio_actual] - tabla[anio_base]

    cambio_total = tabla['aporte_pp'].sum()
    tabla['porcentaje_del_cambio'] = (
        tabla['aporte_pp'] / cambio_total * 100 if cambio_total != 0 else 0.0
    )

    tabla = tabla.reset_index().rename(columns={columna_grupo: 'grupo', 'index': 'grupo'})
    tabla['nombre'] = tabla['grupo'].map(GRUPOS_OCUPACIONALES).fillna('Sin clasificar')

    return tabla.sort_values('aporte_pp', ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Hallazgos
# ---------------------------------------------------------------------------

def calcular_hallazgos(df, periodo, umbral, metricas=None, contraste_ipc=None):
    """
    Calcula los hallazgos del periodo frente al año anterior.

    Parámetros:
        df (DataFrame): población analítica con grupo_ocupacional.
        periodo (int): año que se informa.
        umbral (float): umbral de ingreso en soles del año base.
        metricas (dict, opcional): métricas guardadas por preparar.py.
        contraste_ipc (DataFrame, opcional): variación del IPC INEI y BCRP.

    Retorna:
        list[dict]: hallazgos con cifra, comparación, variación y relevancia.
    """
    base = periodo - 1
    anios = set(df['anio'].unique())

    if periodo not in anios or base not in anios:
        raise ValueError(
            f"Para informar {periodo} se necesitan datos de {periodo} y {base}; "
            f"hay datos de {sorted(int(a) for a in anios)}."
        )

    anual = resumen_anual(df).set_index('anio')
    hallazgos = []

    # 1. Titular: porcentaje que alcanza el umbral frente al año anterior
    actual = anual.loc[periodo, 'porcentaje_umbral']
    anterior = anual.loc[base, 'porcentaje_umbral']
    hallazgos.append({
        'id': 'proporcion_umbral',
        'tipo': 'Variación',
        'titular': True,
        'descripcion': f'Personas con ingreso igual o mayor a S/ {_num(umbral, 0)}',
        'valor_actual': round(actual, 2),
        'valor_base': round(anterior, 2),
        'unidad': '%',
        'variacion': round(actual - anterior, 2),
        'unidad_variacion': 'pp',
        'comparacion': f'{base}',
        'relevancia': round(abs(actual - anterior), 2)
    })

    # 2. Ingreso mediano real frente al año anterior (y la inflación del BCRP)
    mediana_actual = anual.loc[periodo, 'ingreso_mediano']
    mediana_base = anual.loc[base, 'ingreso_mediano']
    variacion_mediana = (mediana_actual / mediana_base - 1) * 100

    hallazgo_ingreso = {
        'id': 'ingreso_mediano',
        'tipo': 'Variación',
        'titular': False,
        'descripcion': 'Ingreso mensual mediano en soles constantes del año base',
        'valor_actual': round(mediana_actual, 2),
        'valor_base': round(mediana_base, 2),
        'unidad': 'S/',
        'variacion': round(variacion_mediana, 2),
        'unidad_variacion': '%',
        'comparacion': f'{base}',
        'relevancia': round(abs(variacion_mediana), 2)
    }

    if contraste_ipc is not None:
        fila = contraste_ipc[contraste_ipc['anio'] == periodo]
        if not fila.empty:
            hallazgo_ingreso['inflacion_bcrp'] = round(float(fila['variacion_bcrp'].iloc[0]), 2)

    hallazgos.append(hallazgo_ingreso)

    # 3. Contribución: qué grupo explica más el cambio del porcentaje total
    aportes = contribucion_por_grupo(df, periodo, base)
    principal = aportes.iloc[aportes['aporte_pp'].abs().argmax()]
    hallazgos.append({
        'id': 'contribucion_grupo',
        'tipo': 'Contribución',
        'titular': False,
        'descripcion': f'Grupo que más explica el cambio: {principal["nombre"]}',
        'grupo': str(principal['grupo']),
        'nombre_grupo': principal['nombre'],
        'valor_actual': round(float(principal['aporte_pp']), 2),
        'valor_base': round(actual - anterior, 2),
        'unidad': 'pp',
        'variacion': round(float(principal['porcentaje_del_cambio']), 2),
        'unidad_variacion': '% del cambio',
        'comparacion': f'cambio total {base}-{periodo}',
        'relevancia': round(abs(float(principal['aporte_pp'])), 2)
    })

    # 4. Brecha entre grupos ocupacionales (ranking) frente al año anterior
    grupos_actual = tabla_por_grupo(df, periodo)
    grupos_base = tabla_por_grupo(df, base)

    # Solo grupos con al menos 1 % de las observaciones, para no comparar
    # grupos muy pequeños
    grandes = grupos_actual[grupos_actual['peso'] >= 1].sort_values('porcentaje_umbral')
    bajo = grandes.iloc[0]
    alto = grandes.iloc[-1]
    brecha_actual = alto['porcentaje_umbral'] - bajo['porcentaje_umbral']

    base_indexada = grupos_base.set_index('grupo')['porcentaje_umbral']
    brecha_base = base_indexada.get(alto['grupo']) - base_indexada.get(bajo['grupo'])

    hallazgos.append({
        'id': 'brecha_grupos',
        'tipo': 'Ranking',
        'titular': False,
        'descripcion': f'Brecha entre {alto["nombre"]} y {bajo["nombre"]}',
        'grupo_alto': str(alto['grupo']),
        'porcentaje_alto': round(float(alto['porcentaje_umbral']), 2),
        'grupo_bajo': str(bajo['grupo']),
        'porcentaje_bajo': round(float(bajo['porcentaje_umbral']), 2),
        'valor_actual': round(float(brecha_actual), 2),
        'valor_base': round(float(brecha_base), 2),
        'unidad': 'pp',
        'variacion': round(float(brecha_actual - brecha_base), 2),
        'unidad_variacion': 'pp',
        'comparacion': f'{base}',
        'relevancia': round(abs(float(brecha_actual - brecha_base)), 2)
    })

    # 5. Modelo frente a la línea base
    if metricas is not None:
        prueba = metricas['prueba']
        hallazgos.append({
            'id': 'modelo',
            'tipo': 'Comparación con línea base',
            'titular': False,
            'al_final': True,
            'descripcion': 'Capacidad del modelo para identificar a quien alcanza el umbral',
            'valor_actual': round(prueba['recall'] * 100, 2),
            'valor_base': 0.0,
            'auc': round(prueba['roc_auc'], 4),
            'auc_base': 0.5,
            'unidad': '% identificado',
            'variacion': round(prueba['recall'] * 100, 2),
            'unidad_variacion': 'pp',
            'comparacion': 'línea base (clase más frecuente)',
            'relevancia': round((prueba['roc_auc'] - 0.5) * 100, 2)
        })

    return hallazgos


def priorizar_hallazgos(hallazgos, maximo=5, umbral_relevancia=0.0):
    """
    Ordena los hallazgos para el informe.

    El titular (variación frente al año anterior) va primero. Los hallazgos
    de negocio se ordenan por relevancia y se conservan los que alcanzan el
    umbral. El hallazgo del modelo, que no es de negocio, va al final.
    """
    titulares = [h for h in hallazgos if h.get('titular')]
    finales = [h for h in hallazgos if h.get('al_final') and not h.get('titular')]
    negocio = sorted(
        (h for h in hallazgos if not h.get('titular') and not h.get('al_final')),
        key=lambda h: h['relevancia'],
        reverse=True
    )
    negocio = [h for h in negocio if h['relevancia'] >= umbral_relevancia]

    return (titulares + negocio + finales)[:maximo]


# ---------------------------------------------------------------------------
# Plantillas (redacción determinista)
# ---------------------------------------------------------------------------

def _num(valor, decimales=2):
    """Número con punto decimal y espacio como separador de miles."""
    texto = f'{valor:,.{decimales}f}'
    return texto.replace(',', ' ')


def frase_hallazgo(h, periodo):
    """Convierte un hallazgo en una frase en español con sus cifras exactas."""
    base = periodo - 1

    if h['id'] == 'proporcion_umbral':
        verbo = 'subió' if h['variacion'] >= 0 else 'bajó'
        return (
            f"En {periodo}, el {_num(h['valor_actual'])} % de las personas con ingreso "
            f"declarado alcanzó el umbral, frente al {_num(h['valor_base'])} % de {base}: "
            f"{verbo} {_num(abs(h['variacion']))} puntos porcentuales."
        )

    if h['id'] == 'ingreso_mediano':
        verbo = 'creció' if h['variacion'] >= 0 else 'cayó'
        frase = (
            f"El ingreso mensual mediano en soles constantes fue S/ {_num(h['valor_actual'])} "
            f"en {periodo}: {verbo} {_num(abs(h['variacion']))} % frente a "
            f"S/ {_num(h['valor_base'])} en {base}"
        )
        if 'inflacion_bcrp' in h:
            frase += f" (ya descontada la inflación, que fue {_num(h['inflacion_bcrp'])} % según el BCRP)"
        return frase + '.'

    if h['id'] == 'contribucion_grupo':
        return (
            f"El grupo {h['nombre_grupo']} aportó {_num(h['valor_actual'])} de los "
            f"{_num(h['valor_base'])} puntos de cambio entre {base} y {periodo} "
            f"({_num(h['variacion'])} % del cambio)."
        )

    if h['id'] == 'brecha_grupos':
        nombre_alto = GRUPOS_OCUPACIONALES.get(h['grupo_alto'], h['grupo_alto'])
        nombre_bajo = GRUPOS_OCUPACIONALES.get(h['grupo_bajo'], h['grupo_bajo'])
        sentido = 'se amplió' if h['variacion'] >= 0 else 'se redujo'
        return (
            f"En {periodo}, el {_num(h['porcentaje_alto'])} % de {nombre_alto} alcanzó el umbral, "
            f"frente al {_num(h['porcentaje_bajo'])} % de {nombre_bajo}: una brecha de "
            f"{_num(h['valor_actual'])} puntos que {sentido} {_num(abs(h['variacion']))} puntos "
            f"frente a {base}."
        )

    if h['id'] == 'modelo':
        return (
            f"El modelo identificó al {_num(h['valor_actual'])} % de quienes alcanzan el umbral "
            f"en {periodo} (AUC {h['auc']:.4f}), frente al 0 % y AUC 0.5 de la línea base."
        )

    return h['descripcion']


def recomendacion_plantilla(hallazgos, periodo):
    """Recomendación determinista a partir de los hallazgos."""
    por_id = {h['id']: h for h in hallazgos}
    partes = []

    if 'brecha_grupos' in por_id:
        h = por_id['brecha_grupos']
        nombre_alto = GRUPOS_OCUPACIONALES.get(h['grupo_alto'], h['grupo_alto'])
        partes.append(
            f"Priorizar la oferta de productos con requisito de ingreso en el grupo "
            f"{nombre_alto} ({_num(h['porcentaje_alto'])} % alcanza el umbral en {periodo})"
        )

    if 'modelo' in por_id:
        h = por_id['modelo']
        partes.append(
            f"usar el modelo solo como filtro inicial, porque deja sin identificar al "
            f"{_num(100 - h['valor_actual'])} % de quienes alcanzan el umbral, y confirmar "
            f"el ingreso con documentos"
        )

    if not partes:
        return 'Revisar los hallazgos con el área comercial antes de decidir.'

    return '; '.join(partes) + '.'


def resumen_plantillas(hallazgos, periodo):
    """Resumen completo redactado solo con plantillas."""
    return {
        'resumen': ' '.join(frase_hallazgo(h, periodo) for h in hallazgos),
        'recomendacion': recomendacion_plantilla(hallazgos, periodo)
    }


# ---------------------------------------------------------------------------
# IA como componente: prompt, llamada, lectura y verificación
# ---------------------------------------------------------------------------

def _datos_para_prompt(hallazgos):
    """Hallazgos agregados que se envían al modelo (sin microdatos)."""
    campos_excluidos = {'relevancia', 'titular', 'al_final'}
    return [
        {clave: valor for clave, valor in h.items() if clave not in campos_excluidos}
        for h in hallazgos
    ]


def construir_prompt(hallazgos, periodo, umbral):
    """
    Prompt en cinco partes: rol, contexto, datos, instrucciones y formato.
    """
    datos = json.dumps(_datos_para_prompt(hallazgos), ensure_ascii=False, indent=2, default=str)

    return f"""ROL
Eres analista de riesgos de Financiera Solución, una entidad financiera peruana. Escribes para la gerencia comercial.

CONTEXTO
Informe del año {periodo}, comparado con {periodo - 1}. Los datos provienen de la Encuesta Nacional de Hogares (ENAHO, INEI). El objetivo es saber qué parte de las personas con ingreso declarado alcanza un ingreso mensual de S/ {umbral:.0f} en soles constantes de 2025 y qué segmentos ocupacionales lo explican. Los montos están en soles; las variaciones de porcentajes están en puntos porcentuales (pp).

DATOS
Hallazgos ya calculados y verificados (JSON):
{datos}

INSTRUCCIONES
- Escribe un resumen de 3 a 5 frases en español.
- Empieza por el hallazgo proporcion_umbral (comparación con el año anterior).
- Usa solo cifras que aparezcan en los datos, escritas igual que en el JSON, con punto decimal y sin separador de miles. No calcules, no redondees y no inventes cifras.
- No supongas causas que no estén en los datos.
- Incluye una recomendación accionable de una frase para la gerencia comercial.

FORMATO
Responde solo con un objeto JSON con estas claves:
{{"resumen": "texto", "cifras_usadas": [lista de números citados], "recomendacion": "texto"}}"""


def redactar_gemini(prompt, modelo, clave, timeout_s=60):
    """
    Envía el prompt a la API de Gemini y devuelve el texto de la respuesta.

    La clave se recibe por parámetro; preparar.py e informe.py la leen de
    una variable de entorno, nunca del código ni de config.json.
    """
    from google import genai
    from google.genai import types

    cliente = genai.Client(
        api_key=clave,
        http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
    )

    respuesta = cliente.models.generate_content(
        model=modelo,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type='application/json',
            temperature=0.2
        )
    )

    return respuesta.text


def leer_json(texto):
    """
    Convierte la respuesta del modelo en un diccionario y comprueba sus claves.
    """
    if not texto:
        raise ValueError("La respuesta del modelo está vacía.")

    limpio = texto.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    datos = json.loads(limpio)

    if not isinstance(datos, dict):
        raise ValueError("La respuesta del modelo no es un objeto JSON.")

    faltan = CLAVES_RESPUESTA - datos.keys()

    if faltan:
        raise ValueError(f"La respuesta no trae: {sorted(faltan)}")

    return datos


def numeros_del_texto(texto):
    """
    Extrae los números de un texto en español.

    Acepta separador de miles con espacio o coma ("1 500", "1,500") y
    decimal con punto o coma ("47.73", "47,73").
    """
    normalizado = re.sub(r'(?<=\d)[  ,](?=\d{3}(?!\d))', '', texto)
    normalizado = re.sub(r'(?<=\d),(?=\d{1,2}(?!\d))', '.', normalizado)

    return [token for token in re.findall(r'\d+(?:\.\d+)?', normalizado)]


def cifras_permitidas(hallazgos, periodo, umbral):
    """Valores numéricos que el resumen puede citar."""
    valores = {float(periodo), float(periodo - 1), float(umbral), 2025.0}

    for h in hallazgos:
        for valor in h.values():
            if isinstance(valor, (int, float)) and not isinstance(valor, bool):
                valores.add(float(valor))
                valores.add(abs(float(valor)))

    return valores


def verificar_resumen(respuesta, hallazgos, periodo, umbral):
    """
    Devuelve las cifras citadas en el resumen o la recomendación que no
    están en los hallazgos. Un conjunto vacío significa que pasa la verificación.

    Una cifra se acepta si coincide con un valor permitido redondeado a los
    mismos decimales con que fue escrita.
    """
    permitidas = cifras_permitidas(hallazgos, periodo, umbral)
    texto = f"{respuesta['resumen']} {respuesta['recomendacion']}"
    no_encontradas = set()

    for token in numeros_del_texto(texto):
        decimales = len(token.split('.')[1]) if '.' in token else 0
        cifra = float(token)

        if not any(round(valor, decimales) == cifra for valor in permitidas):
            no_encontradas.add(cifra)

    return no_encontradas


def generar_resumen(hallazgos, periodo, umbral, redactar=None, reintentos=1,
                    motivo_sin_ia='IA no solicitada'):
    """
    Obtiene el resumen del informe con la IA verificada o con plantillas.

    Parámetros:
        hallazgos (list): hallazgos priorizados.
        periodo (int): año informado.
        umbral (float): umbral de ingreso.
        redactar (callable, opcional): función prompt -> texto. Si es None,
            se usan directamente las plantillas.
        reintentos (int): reintentos si la respuesta no es un JSON válido.
        motivo_sin_ia (str): motivo que se registra cuando redactar es None.

    Retorna:
        dict: resumen, recomendacion, fuente ('ia' o 'plantillas'), motivo,
        prompt, respuestas crudas y resultado de la verificación.
    """
    resultado = {
        'fuente': 'plantillas',
        'motivo': motivo_sin_ia,
        'version_prompt': VERSION_PROMPT,
        'prompt': None,
        'respuestas_crudas': [],
        'cifras_no_encontradas': []
    }

    if redactar is not None:
        prompt = construir_prompt(hallazgos, periodo, umbral)
        resultado['prompt'] = prompt

        for intento in range(1, reintentos + 2):
            try:
                texto = redactar(prompt)
            except Exception as error:
                resultado['motivo'] = f'Error al llamar al modelo: {type(error).__name__}: {error}'
                log.warning("No se pudo llamar al modelo (%s): se usan plantillas", type(error).__name__)
                break

            resultado['respuestas_crudas'].append(texto)

            try:
                respuesta = leer_json(texto)
            except (ValueError, json.JSONDecodeError) as error:
                resultado['motivo'] = f'Respuesta no válida: {error}'
                log.warning("Intento %d: respuesta no válida (%s)", intento, error)
                continue

            no_encontradas = verificar_resumen(respuesta, hallazgos, periodo, umbral)
            resultado['cifras_no_encontradas'] = sorted(no_encontradas)

            if no_encontradas:
                resultado['motivo'] = f'Cifras que no están en los hallazgos: {sorted(no_encontradas)}'
                log.warning(
                    "La IA citó cifras que no están en los hallazgos %s: se usan plantillas",
                    sorted(no_encontradas)
                )
                break

            resultado.update({
                'fuente': 'ia',
                'motivo': 'Respuesta verificada: todas las cifras están en los hallazgos',
                'resumen': respuesta['resumen'],
                'recomendacion': respuesta['recomendacion']
            })
            log.info("Resumen redactado por la IA y verificado (intento %d)", intento)
            return resultado

    resultado.update(resumen_plantillas(hallazgos, periodo))

    return resultado
