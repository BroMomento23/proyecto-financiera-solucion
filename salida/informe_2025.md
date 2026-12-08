# Informe automático — Financiera Solución, 2025

Ingresos laborales en la ENAHO: 2025 frente a 2024. Generado el 2026-12-08 00:57.

## Resumen

En el año 2025, el porcentaje de personas con ingreso igual o mayor a S/ 1 500 se ubicó en 47.73 %, lo que representa una variación de 2.97 pp respecto al 2024. El ingreso mensual mediano en soles constantes del año base alcanzó los 1380.0 S/, con una variación de 4.61 % frente al 2024. El grupo que más explica el cambio fueron los Trabajadores no calificados con una contribución de 1.45 pp al cambio total 2024-2025. Asimismo, la brecha entre Profesionales científicos e intelectuales con 88.44 % y Trabajadores de servicios y vendedores con 22.36 % mostró un valor actual de 66.08 pp. Finalmente, la capacidad del modelo para identificar a quien alcanza el umbral fue de 64.32 % identificado con un AUC de 0.8275.

**Recomendación:** Utilizar el modelo con AUC de 0.8275 para enfocar las campañas comerciales en los segmentos que superan el umbral de ingresos y optimizar la colocación de productos financieros.

*Resumen redactado por Gemini (Google) (gemini-3.5-flash-lite) y verificado en el código: todas sus cifras están en la tabla de hallazgos.*

## Hallazgos priorizados

El titular es la variación frente al año anterior; los demás se ordenan por relevancia
(magnitud de la variación en puntos o porcentaje).

| N.º | Tipo | Hallazgo | Relevancia |
|---|---|---|---|
| 1 | Variación | En 2025, el 47.73 % de las personas con ingreso declarado alcanzó el umbral, frente al 44.76 % de 2024: subió 2.97 puntos porcentuales. | 2.97 |
| 2 | Variación | El ingreso mensual mediano en soles constantes fue S/ 1 380.00 en 2025: creció 4.61 % frente a S/ 1 319.15 en 2024 (ya descontada la inflación, que fue 1.50 % según el BCRP). | 4.61 |
| 3 | Contribución | El grupo Trabajadores no calificados aportó 1.45 de los 2.97 puntos de cambio entre 2024 y 2025 (48.91 % del cambio). | 1.45 |
| 4 | Ranking | En 2025, el 88.44 % de Profesionales científicos e intelectuales alcanzó el umbral, frente al 22.36 % de Trabajadores de servicios y vendedores: una brecha de 66.08 puntos que se amplió 0.79 puntos frente a 2024. | 0.79 |
| 5 | Comparación con línea base | El modelo identificó al 64.32 % de quienes alcanzan el umbral en 2025 (AUC 0.8275), frente al 0 % y AUC 0.5 de la línea base. | 32.75 |

## Evolución

![Evolución](grafico_evolucion_2025.png)

## Por grupo ocupacional

![Grupos](grafico_grupos_2025.png)

| Grupo | Ocupación | Obs. | % del total | % ≥ umbral 2024 | % ≥ umbral 2025 | Variación (pp) |
|---|---|---|---|---|---|---|
| 0 | Fuerzas armadas y policiales | 246 | 0.99 | 99.07 | 98.78 | -0.29 |
| 1 | Directivos y gerentes | 175 | 0.71 | 94.09 | 93.14 | -0.95 |
| 2 | Profesionales científicos e intelectuales | 3355 | 13.54 | 86.06 | 88.44 | +2.37 |
| 3 | Técnicos de nivel medio | 2440 | 9.85 | 66.40 | 70.74 | +4.34 |
| 8 | Operadores de máquinas e instalaciones | 1475 | 5.95 | 65.03 | 68.07 | +3.04 |
| 4 | Empleados de oficina | 2615 | 10.56 | 59.26 | 60.88 | +1.62 |
| 6 | Agricultores y trabajadores agropecuarios calificados | 129 | 0.52 | 53.47 | 55.81 | +2.34 |
| 7 | Operarios y artesanos | 1422 | 5.74 | 38.09 | 44.51 | +6.43 |
| 9 | Trabajadores no calificados | 9998 | 40.36 | 24.45 | 27.73 | +3.27 |
| 5 | Trabajadores de servicios y vendedores | 2916 | 11.77 | 20.78 | 22.36 | +1.58 |

## Modelo de clasificación

Validación cruzada agrupada por persona (VC) con los años anteriores a
2025, frente a una línea base que predice siempre la clase más
frecuente, y evaluación única sobre 2025.

| Métrica | Línea base (VC) | Modelo (VC) | Modelo, prueba 2025 |
|---|---|---|---|
| accuracy | 0.5791 | 0.7736 | 0.7531 |
| f1 | 0.0000 | 0.6996 | 0.7132 |
| precision | 0.0000 | 0.7926 | 0.8003 |
| recall | 0.0000 | 0.6262 | 0.6432 |
| roc_auc | 0.5000 | 0.8372 | 0.8275 |

## Fuentes

- ENAHO panel 2021-2025, módulo 500 (INEI): microdatos del INEI.
- Índice de Precios al Consumidor nacional (INEI): instantánea `ipc_nacional_inei_20261112.xlsx`, consulta del 2026-11-12.
- Serie PM05217PA, IPC promedio anual (variación %), BCRP: instantánea `bcrp_PM05217PA_20261115.json`, consulta del 2026-11-15.

## Limitaciones

- El umbral de S/ 1 500 es una decisión analítica del equipo, no un criterio de aprobación crediticia.
- La conversión de la frecuencia de pago a ingreso mensual es aproximada.
- Las cifras son de la muestra con ingreso declarado y no usan factores de expansión: no representan a toda la población del Perú.
- La relación entre ocupación e ingreso no es causal.
