# Registro de uso de inteligencia artificial — Financiera Solución (Grupo 2\)

Este registro documenta el uso de IA como asistente durante el desarrollo y como componente del informe automático.&nbsp;

## Resumen de intervenciones

| N.º | Fecha | Herramienta | Tipo de uso | Propósito |
| :---- | :---- | :---- | :---- | :---- |
| 1 | 16/11/2026 | OpenAI ChatGPT | Asistente | Orientación sobre preprocesamiento con `ColumnTransformer` |
| 2 | 16/11/2026 | OpenAI ChatGPT | Asistente | Orientación sobre validación cruzada agrupada frente a `DummyClassifier` |
| 3 | 16/11/2026 | OpenAI ChatGPT | Asistente | Orientación sobre persistencia y recuperación del pipeline con Joblib |
| 4 | 02/12/2026 | OpenAI ChatGPT | Asistente | Organización del trabajo final, revisión de la estructura y comprobaciones |
| 5 | 02/12/2026 | Google Gemini (`gemini-3.5-flash-lite`) | Componente del proceso | Redacción del resumen del informe automático con verificación programática de cifras |

&nbsp;

---

## 1\. Preprocesamiento con `ColumnTransformer`

| Campo | Contenido |
| :---- | :---- |
| Fecha | 16/11/2026 |
| Herramienta | OpenAI ChatGPT |
| Propósito | Construir el preprocesador con una rama numérica (imputación por mediana y escalado) y otra categórica (imputación por moda y One-Hot), ajustado solo con `X_train` |
| Prompt (resumen) | Se describieron las variables `anio`, `condicion_laboral` y `grupo_ocupacional`; quiero un `ColumnTransformer` con subpipelines, nombres de pasos `imputar`, `escalar` y `codificar`, ajuste solo con `X_train` y sin modificar los DataFrames originales |
| Respuesta (resumen) | Orientaciones para construir dos subpipelines y combinarlos con `ColumnTransformer`; el equipo implementó la solución en el código del proyecto |
| Verificación realizada | Se comprobaron dimensiones (89 815 × 13 y 24 771 × 13), ausencia de NaN e infinitos, medianas del imputador iguales a las calculadas con `X_train` y ajuste del escalador con el conjunto de entrenamiento |
| Corrección aplicada | No fue necesaria una corrección funcional: las comprobaciones del equipo pasaron |

## 2\. Validación cruzada y comparación con la línea base

| Campo | Contenido |
| :---- | :---- |
| Fecha | 16/11/2026 |
| Herramienta | OpenAI ChatGPT |
| Propósito | Evaluar el pipeline con `GroupKFold` agrupado por `numper` frente a un `DummyClassifier` |
| Prompt (resumen) | Quiero hacer el `cross_validate` con cinco métricas, las mismas particiones para ambos modelos, sin utilizar `X_test` y con el preprocesamiento aprendido dentro de cada partición |
| Respuesta (resumen) | Orientaciones para evaluar ambos modelos con las mismas particiones y resumir promedios y desviaciones; el equipo implementó el procedimiento |
| Verificación realizada | Se comprobó que ninguna persona apareciera simultáneamente en entrenamiento y validación dentro de cada una de las cinco particiones |
| Corrección aplicada | El ejemplo sugerido utilizaba `pipeline_clasificacion`, nombre que no correspondía a la variable del notebook; el equipo lo sustituyó por `pipeline_modular` |

## 3\. Guardar y recuperar el pipeline

| Campo | Contenido |
| :---- | :---- |
| Fecha | 16/11/2026 |
| Herramienta | OpenAI ChatGPT |
| Propósito | Persistir el pipeline con Joblib y comprobar que el modelo recuperado mantuviera sus predicciones |
| Prompt (resumen) | Quiero guardar el pipeline en `modelos/`, cargarlo en `pipeline_recuperado`, comparar predicciones sobre `X_test` y registrar versiones |
| Respuesta (resumen) | Orientaciones sobre `joblib.dump`, `joblib.load`, `numpy.array_equal` y registro de versiones; el equipo implementó la solución |
| Verificación realizada | Las 24 771 predicciones fueron idénticas después de guardar y cargar el pipeline (`array_equal` devolvió `True`) |
| Corrección aplicada | Se utilizó el nombre real del objeto entrenado (`pipeline_modular`) en lugar del nombre ilustrativo `pipeline_clasificacion` |

## 4\. Organización y revisión del trabajo final

| Campo | Contenido |
| :---- | :---- |
| Fecha | 02/12/2026 |
| Herramienta | OpenAI ChatGPT |
| Propósito | Orientar la organización del trabajo final sobre el código existente, revisar la estructura, pruebas, informe automático y notebook |
| Prompt (resumen) | Se pidió revisar el proyecto integrador, reutilizar los avances anteriores y evitar inventar datos o rehacer componentes que ya funcionaban |
| Respuesta (resumen) | Se recomendaron módulos reutilizables, pruebas, configuración externa, documentación, validación de la IA y un notebook que explicara el flujo completo importando los módulos |
| Verificación realizada | El equipo ejecutó el proceso con los datos del proyecto, contrastó cifras de control, comparó variantes de atributos mediante validación cruzada y ejecutó las pruebas automatizadas |
| Corrección aplicada | Se mantuvo la ocupación detallada agrupada al comparar las variantes, porque el resultado de validación cruzada fue superior al de la variante más agregada. También se corrigieron textos del notebook que no coincidían con los resultados calculados |

## 5\. IA como componente: redacción verificada del informe automático

| Campo | Contenido |
| :---- | :---- |
| Fecha | 02/12/2026, según el log de ejecución de `python informe.py --mes 2025` en Colab |
| Herramienta | Google Gemini, modelo `gemini-3.5-flash-lite`, invocado desde `insights.redactar_gemini` mediante el SDK `google-genai`. La clave se obtuvo de los Secretos de Colab con el nombre `GEMINI_API_KEY` |
| Propósito | Redactar un resumen y una recomendación del informe automático a partir de los cinco hallazgos agregados ya calculados |
| Prompt (resumen) | Prompt estructurado en rol, contexto, datos, instrucciones y formato, versión `v1`, generado por `insights.construir_prompt`. Envía hallazgos agregados en JSON; no envía microdatos ni `numper`. Solicita un resumen de 3 a 5 frases y salida JSON. El prompt y la respuesta se conservan en `salida/respuesta_ia_2025.json` |
| Respuesta (resumen) | Gemini generó cinco frases con los resultados de 2025: porcentaje que alcanza el umbral, ingreso mediano real, contribución por grupo ocupacional, brecha entre grupos y métricas del modelo. La recomendación inicial propuso usar el modelo para focalizar campañas comerciales |
| Verificación realizada | **Automática:** la respuesta fue JSON válida al primer intento y las 13 cifras citadas coincidieron con cifras de los hallazgos (`cifras_no_encontradas: []`). **Revisión humana:** se observó que la redacción repetía nombres de campos, mezclaba cifras y porcentajes sin suficiente contexto y emplea términos técnicos como AUC y pp para una audiencia gerencial. También se detectó que la validación numérica no evalúa por sí sola la pertinencia comercial de una recomendación. |
| Corrección aplicada | Se conservó la respuesta original de Gemini en `salida/respuesta_ia_2025.json` como evidencia. Para el informe ejecutivo dirigido a gerencia, el equipo elaboró una recomendación revisada: piloto comercial controlado, punto de corte definido con el área de riesgos y verificación documental de ingresos. Así se corrigió la interpretación sin alterar los datos ni presentar la respuesta original de Gemini como texto final incuestionable. |

&nbsp;

---

## Reflexión del equipo

La IA ayudó a convertir el trabajo exploratorio en módulos reutilizables, proponer pruebas de regresión y revisar la estructura del pipeline. También permitió incorporar una primera redacción automática del informe. Sin embargo, las decisiones analíticas permanecieron bajo responsabilidad del equipo: el umbral de S/ 1 500, la separación temporal entre entrenamiento y prueba, el tratamiento de ocupaciones con pocos casos y la interpretación de los resultados.

Durante el desarrollo se detectaron sugerencias que no podían aceptarse sin comprobación. Una respuesta utilizó el nombre de una variable que no existía en el notebook y otra recomendó descartar una variante de ocupación sin comprobar primero su rendimiento. El equipo verificó los nombres de columnas, las cifras de control, la separación de personas entre entrenamiento y validación, la ausencia de variables con fuga de información y el desempeño en el año 2025\. La comparación de variantes permite elegir la configuración con mejor resultado de validación cruzada.

En el componente generativo, el código comprueba que la respuesta sea JSON válida y que las cifras citadas existan en los hallazgos; cuando la respuesta no cumple esas condiciones, utiliza plantillas. La revisión humana sigue siendo indispensable: la coincidencia de las cifras no garantiza que la redacción sea clara ni que la recomendación sea adecuada para el negocio. Por ello, el equipo revisó el lenguaje del informe ejecutivo y mantuvo una recomendación de piloto controlado, sin delegar en el modelo la aprobación de créditos ni la evaluación de solvencia. El principal aprendizaje fue que una respuesta plausible no sustituye la ejecución reproducible, las pruebas, la revisión del contexto y la responsabilidad del equipo sobre las decisiones finales.