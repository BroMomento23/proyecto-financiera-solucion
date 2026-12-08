# Financiera Solución — Proyecto integrador

**Curso:** Fundamentos de Programación · Maestría en Ciencia de Datos para los Negocios, Universidad de Lima **Grupo:** 2

## Integrantes del equipo

- Elizabeth Tello Jiménez  
- Jesus Zarate Osorio  
- Carlos Vitancio Ortiz

## 1\. Pregunta de negocio y decisión que apoya

> ¿Con información laboral básica de una persona (año, si trabaja, su ocupación y sus horas habituales) se puede anticipar si su ingreso mensual alcanza **S/ 1 500 en soles constantes de 2025**?

**Decisión que apoya:** a qué segmentos ocupacionales priorizar en la oferta de productos que exigen un ingreso mínimo y si un modelo sencillo sirve como filtro inicial antes de pedir el sustento de ingresos.

El umbral de S/ 1 500 es una decisión analítica del equipo. El modelo no aprueba créditos ni mide por sí solo la solvencia de una persona.

## 2\. Diagrama del proceso

```
 FUENTES
 ENAHO panel  (datos/)      ─┐
 IPC del INEI (datos_web/)  ─┼──>  preparar.py
 BCRP, API    (datos_api/)  ─┘
                                   INTEGRACIÓN
                                   formato longitudinal · factores del IPC (unión validada)
                                   contraste INEI-BCRP (unión validada) · cifras de control
                                         │
                                         ▼
                                   PREPARACIÓN
                                   ingreso real y objetivo · separación 2021-2024 / 2025
                                   pipeline: validar → atributos → imputar horas → agrupar ocupaciones
                                             → imputación, escalado y One-Hot → regresión logística
                                   validación cruzada frente a la línea base → modelos/ · salida/
                                         │
                                         ▼
                                   INFORME (informe.py)
                                   hallazgos comparados y priorizados (insights.py)
                                   Gemini redacta → el código verifica cada cifra → salida/informe_<año>.md
```

## 3\. Instalación y ejecución en Google Colab

El proceso completo se ejecuta con cuatro órdenes en una sesión nueva de Colab. No requiere ninguna clave: sin la clave de Gemini, el informe se redacta con plantillas.

**Paso 1\. Subir y descomprimir el ZIP.** Suba `proyecto_grupo2_entrega_final.zip` a la raíz de **Mi unidad** de Google Drive. En una celda de Colab:

```py
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive
!unzip -oq proyecto_grupo2_entrega_final.zip -d /content/drive/MyDrive/
```

El ZIP crea una única carpeta `Mi unidad/proyecto_grupo2/`; no debe quedar otra carpeta `proyecto_grupo2` dentro de ella. Si ya descomprimió el ZIP, omita el comando `unzip`.

También puede clonarlo desde GitHub en `/content` en lugar de usar Drive. Conserve la carpeta de destino `/content/proyecto_grupo2`, que es la que busca el notebook:

```py
!git clone https://github.com/BroMomento23/proyecto-financiera-solucion.git /content/proyecto_grupo2
```

El repositorio es privado: Colab pedirá autenticarse con una cuenta que tenga acceso. Si no desea configurar un token, use el ZIP del Paso 1.

**Paso 2\. Entrar a la carpeta.** En una celda de Colab:

```py
%cd /content/drive/MyDrive/proyecto_grupo2
```

(o `%cd /content/proyecto_grupo2` si lo clonó).

**Paso 3 (opcional). Clave de Gemini.** Ver la sección 6\.

**Paso 4\. Ejecutar las cinco órdenes:**

```py
!pip install -r requirements.txt
!python -m pip check
!python preparar.py --config config.json
!python informe.py --mes 2025
!python -m pytest -q
```

&nbsp;

| Orden | Tiempo aproximado | Resultado esperado |
| :---- | :---- | :---- |
| `pip install -r requirements.txt` | 1 min | Dependencias instaladas |
| `!python -m pip check&nbsp;` | \~ 1 s | `No broken requirements found.`&nbsp; |
| `python preparar.py --config config.json` | \~43 s en la ejecución registrada | Termina con `Proceso terminado`; las siete cifras de control dicen `(cuadra)` |
| `python informe.py --mes 2025` | \~10 s en la ejecución registrada | Termina con `Informe terminado` |
| `python -m pytest -q` | 4–6 s en la ejecución registrada | `52 passed` |

Paso 5\. Notebook de informe. Abra informe.ipynb en Colab (doble clic en Drive) y elija Entorno de ejecución → Reiniciar sesión y ejecutar todo. El notebook ubica la carpeta del proyecto, vuelve a ejecutar las cuatro órdenes y explica los resultados.

### Parámetros de los scripts

```
python preparar.py --config config.json [--actualizar] [--desde-sav RUTA] [--nivel-log DEBUG|INFO|WARNING]
python informe.py  --mes AAAA [--config config.json] [--sin-ia] [--nivel-log DEBUG|INFO|WARNING]
```

&nbsp;

| Parámetro | Uso |
| :---- | :---- |
| `--config` | Archivo de configuración (por defecto `config.json`) |
| `--actualizar` | Vuelve a consultar el IPC del INEI y la API del BCRP y guarda instantáneas nuevas con la fecha del día. Después hay que indicar la instantánea nueva en `config.json` |
| `--desde-sav RUTA` | Vuelve a extraer las 28 variables de ENAHO desde el archivo SAV original y reemplaza `datos/enaho_variables_seleccionadas.parquet` |
| `--mes AAAA` | Periodo que se informa. **ENAHO es anual, por lo que el periodo es un año** (2022 a 2025\) y se compara con el año anterior |
| `--sin-ia` | Redacta el resumen del informe solo con plantillas |
| `--nivel-log` | Detalle del registro |

Las carpetas de trabajo (`datos/`, `datos_api/`, `datos_web/`, `modelos/` y `salida/`) se crean automáticamente al ejecutar cualquiera de los dos scripts si no existen, y el log indica cuáles creó. Si falta la extracción de ENAHO pero el SAV está en la ruta de `config.json` (`fuentes.enaho.sav`), `preparar.py` la genera solo. Si falta una instantánea del INEI o del BCRP, la descarga y la guarda con la fecha del día.

Si algo falla, el script deja el error en el log y termina con código de salida 1\. Los mensajes indican la causa (por ejemplo, una cifra de control que no cuadra o una instantánea que falta).

## 4\. Qué produce cada script y dónde lo guarda

| Script | Archivo | Contenido |
| :---- | :---- | :---- |
| `preparar.py` | `salida/dataset_integrado.parquet` | Población analítica: persona-año con ingreso real y variable objetivo |
|  | `salida/contraste_ipc_bcrp.csv` | Variación anual del IPC según el INEI y el BCRP, unida por año |
|  | `salida/metricas.json` | Cifras de control, validación cruzada frente a la línea base, métricas de la prueba 2025 y versiones |
|  | `salida/diccionario_atributos.csv`, `salida/revision_fuga.csv` | Atributos con su hipótesis y decisión de fuga de cada variable |
|  | `modelos/pipeline_clasificacion_financiera.joblib` | Pipeline entrenado (recibe las columnas crudas) |
|  | `salida/preparar.log` | Registro de cada ejecución |
| `informe.py` | `salida/informe_2025.md` | Informe automático: resumen, hallazgos priorizados, tablas, modelo y fuentes |
|  | `salida/hallazgos_2025.csv` | Hallazgos con cifra, comparación y relevancia |
|  | `salida/respuesta_ia_2025.json` | Prompt, respuesta de la IA y resultado de la verificación |
|  | `salida/grafico_evolucion_2025.png`, `salida/grafico_grupos_2025.png` | Gráficos del informe |
|  | `salida/informe.log` | Registro de cada ejecución |

## 5\. Fuentes de datos

| Fuente | Tipo | Instantánea | Fecha de consulta | Condiciones de uso |
| :---- | :---- | :---- | :---- | :---- |
| ENAHO panel 2021-2025, módulo 500 (INEI) | Archivo propio del caso | `datos/enaho_variables_seleccionadas.parquet` (28 variables extraídas del SAV) | La fecha exacta de descarga no quedó registrada en los archivos del proyecto | Microdatos de acceso público; se cita la fuente. `numper` es un código de panel que no identifica a la persona |
| IPC nacional (INEI) | Web | `datos_web/ipc_nacional_inei_20261112.xlsx` | 12 de noviembre de 2026 | Publicación oficial del INEI; se cita la fuente |
| Serie PM05217PA, IPC promedio anual, variación % (BCRP) | API pública, sin clave | `datos_api/bcrp_PM05217PA_20261115.json` | 15 de noviembre de 2026 | Según las Condiciones de Uso de BCRPData, puede reproducirse sin autorización expresa citando la fuente |

- Microdatos ENAHO del INEI: [https\://proyectos.inei.gob.pe/microdatos/](https://proyectos.inei.gob.pe/microdatos/)  
- IPC del INEI: [https\://www\.inei.gob.pe/media/MenuRecursivo/indices\_tematicos/n02\_indice-precios\_al\_consumidor-nivel\_nacional\_oct26\_1.xlsx](https://www.inei.gob.pe/media/MenuRecursivo/indices_tematicos/n02_indice-precios_al_consumidor-nivel_nacional_oct26_1.xlsx)  
- API del BCRP: [https\://estadisticas.bcrp.gob.pe/estadisticas/series/api/PM05217PA/json/2021-1/2025-1/esp](https://estadisticas.bcrp.gob.pe/estadisticas/series/api/PM05217PA/json/2021-1/2025-1/esp) (periodo solicitado: 2021-2025)

**El archivo SAV original (2,6 GB) no se incluye** porque supera el límite de tamaño de GitHub. El proceso usa la extracción de 28 variables guardadas en `datos/`; este Parquet conserva las variables seleccionadas antes de las transformaciones e integraciones del proyecto. La fecha exacta de descarga de los microdatos originales no se conservó en los archivos del equipo, por lo que no se consigna una fecha no verificable. Para regenerar la extracción, descargue `enaho01a-2021-2025-500-panel.sav` del portal de microdatos del INEI, cópielo en `datos/` y ejecute `python preparar.py --config config.json --desde-sav datos/enaho01a-2021-2025-500-panel.sav`.

Las uniones se validan en el código: la del IPC con ENAHO es de muchos a uno, conserva el número de filas y no deja registros sin factor; la del INEI con el BCRP es de uno a uno, no deja años sin dato y exige una diferencia menor que la tolerancia de `config.json`.

## 6\. Claves de API

El único servicio con clave es **Gemini**, que redacta el resumen del informe automático. La clave **no** se escribe en el código ni en `config.json`; `config.json` solo indica el nombre de la variable de entorno (`GEMINI_API_KEY`).

1. Cree una clave en Google AI Studio.  
2. En Colab, abra **Secretos** (ícono de llave), agregue `GEMINI_API_KEY` con la clave y active el acceso del notebook.  
3. Antes de ejecutar `informe.py`, pase la clave a la variable de entorno:

```py
import os
from google.colab import userdata
os.environ['GEMINI_API_KEY'] = userdata.get('GEMINI_API_KEY')
```

Fuera de Colab: `export GEMINI_API_KEY=...` en la terminal.

Si la variable no existe, si la API falla o si la respuesta cita una cifra que no está en los hallazgos, `informe.py` redacta con plantillas, lo indica en el informe y en el log, y termina igual. El modelo de Gemini se cambia en `config.json` (`ia.modelo`).

## Estructura del proyecto

```
proyecto_grupo2/
├── README.md               instrucciones (este archivo)
├── requirements.txt        dependencias con versiones
├── config.json             rutas, fuentes, columnas, cifras de control y modelo (sin claves)
├── preparar.py             extracción → integración → preparación → pipeline guardado
├── informe.py              hallazgos e informe automático
├── extraccion.py           lectura de ENAHO, IPC del INEI (web) y API del BCRP
├── integracion.py          limpieza e integración: IPC, formato longitudinal, ingresos y objetivo
├── atributos.py            atributos, hipótesis, fuga y transformadores propios
├── transformaciones.py     validación de columnas de entrada
├── preparacion.py          pipeline, separación temporal y evaluación
├── insights.py             hallazgos, plantillas y uso verificado de la IA
├── informe.ipynb           notebook de informe
├── registro_ia.md          registro de uso de IA
├── tests/                  pruebas con pytest
├── datos/                  extracción de ENAHO
├── datos_api/              instantánea del BCRP
├── datos_web/              instantánea del IPC del INEI
├── modelos/                pipeline guardado con joblib
├── salida/                 dataset integrado, informe y logs
└── docs/                   informe ejecutivo y presentación (PDF)
```

&nbsp;