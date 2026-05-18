# Sistema de Alerta Temprana — Deserción Escolar Ecuador
### Proyecto con Pipelines de Scikit-learn

**Autora:** Janeth Cristina Castillo Jara  
**Programa:** EDL — Beca GLM, Cohorte 11 · Universidad San Francisco de Quito  
**Año:** 2025

---

## Descripción

Este proyecto implementa un sistema de alerta temprana basado en modelos de aprendizaje automático para predecir el riesgo de deserción escolar en estudiantes de educación secundaria fiscal del Ecuador. El objetivo es facilitar intervenciones preventivas oportunas, antes de que el abandono se consolide.

El análisis utiliza un dataset sintético de **500,000 estudiantes** con una tasa de abandono del **3%**, construido con variables académicas, socioeconómicas e institucionales representativas del contexto educativo ecuatoriano.

---

## Estructura del notebook

| # | Sección |
|---|---------|
| 1 | Librerías y configuración global |
| 2 | Carga y análisis exploratorio (EDA) |
| 3 | Preparación de datos |
| 4 | Preprocesamiento con pipelines |
| 5 | Diseño de modelos |
| 6 | Entrenamiento y evaluación |
| 7 | Comparación estadística (Wilcoxon) |
| 8 | Visualizaciones e importancia de variables |
| 9 | Conclusiones |

---

## Dataset

**Archivo:** `datos_desercion_fiscal_v2_500k.xlsx`  
**Dimensiones:** 500,000 filas × 16 columnas  
**Variable objetivo:** `abandono` (0 = no abandona, 1 = abandona)

### Variables

| Variable | Tipo | Descripción |
|----------|------|-------------|
| `id_estudiante` | int | Identificador único |
| `sexo` | categórica | Sexo del estudiante |
| `edad_cronologica` | int | Edad real del estudiante |
| `edad_esperada` | int | Edad esperada para su grado |
| `grado` | categórica | Grado cursado (8vo — 3ro bachillerato) |
| `zona_geografica` | categórica | Urbana / Rural / Amazónica / Insular |
| `tipo_institucion` | categórica | Fiscal, fiscomisional, particular |
| `nacionalidad` | categórica | Ecuatoriana, venezolana, colombiana, otra |
| `indice_pobreza` | ordinal | Quintil de pobreza (Q1 — Q5) |
| `repeticion_previa` | int | Número de reprobaciones anteriores |
| `calificacion_anual` | float | Promedio de calificaciones anuales |
| `materias_reprobadas` | int | Número de materias reprobadas |
| `inasistencia_anual_pct` | float | Porcentaje de inasistencia |
| `reportes_disciplinarios` | int | Número de reportes de conducta |
| `inseguridad_violencia_plantel` | binaria | Presencia de inseguridad en el plantel (0/1) |
| `abandono` | binaria | Variable objetivo (0/1) |

### Hallazgos del EDA

- La **zona amazónica** y el **quintil Q1** concentran las tasas más altas de abandono.
- Estudiantes de **nacionalidad venezolana** presentan mayor riesgo que los ecuatorianos (población migrante vulnerable).
- La **inseguridad en el plantel** duplica la tasa de abandono respecto a planteles sin inseguridad.

---

## Modelos implementados

Se comparan dos modelos mediante pipelines de Scikit-learn con preprocesamiento integrado:

- **Logistic Regression** — preferido por interpretabilidad y adecuación a clasificación binaria.
- **Random Forest** — modelo de ensemble para capturar relaciones no lineales.

Ambos modelos se optimizan con `GridSearchCV` (5-fold, métrica ROC-AUC) y se evalúan con validación cruzada estratificada (`RepeatedStratifiedKFold`).

---

## Resultados

| Métrica | Logistic Regression | Random Forest |
|---------|--------------------:|-------------:|
| ROC-AUC | **1.0000** | 0.9992 |
| F1-Score | **0.9324** | 0.9116 |
| Recall | **1.0000** | 0.9280 |

- La prueba de **Wilcoxon** (p = 0.0625) indica que no hay diferencia estadísticamente significativa entre modelos.
- **Recomendación:** usar Logistic Regression por su mayor recall (detecta el 100% de los abandonos) e interpretabilidad institucional.

### Top 5 variables predictoras (Random Forest)

| Variable | Importancia |
|----------|------------:|
| `inasistencia_anual_pct` | 0.7896 |
| `calificacion_anual` | 0.0554 |
| `materias_reprobadas` | 0.0240 |
| `inseguridad_violencia_plantel` | 0.0205 |
| `extraedad` | 0.0186 |

---

## Requisitos

```
pandas >= 2.3
numpy >= 2.4
scikit-learn >= 1.8
matplotlib
seaborn
scipy
openpyxl
```

Instalar dependencias:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy openpyxl
```

---

## Ejecución

1. Clonar el repositorio y ubicar el archivo `datos_desercion_fiscal_v2_500k.xlsx` en el mismo directorio que el notebook.
2. Abrir `Proyecto_Pipelines_Desercion.ipynb` en Jupyter Notebook o JupyterLab.
3. Ejecutar las celdas en orden (Kernel → Restart & Run All).

---

## Fundamentación teórica

El proyecto se apoya en:

- **Teoría del Conflicto Social** (Collins, Marx, Coser) — la deserción como expresión de desigualdades estructurales.
- **Teoría del Cambio** — secuencia lógica: detección temprana → intervención oportuna → apoyo personalizado → mayor permanencia.
- **Modelos de predicción educativa con IA** — experiencias en EE.UU., Australia y Argentina como referentes.

---

## Contexto institucional

El sistema está diseñado para articularse con el **Ministerio de Educación del Ecuador (MINEDUC)** y sus fuentes de datos (incluyendo eSIGEF), con miras a un pilotaje y posterior escalabilidad nacional. La propuesta forma parte del trabajo de titulación de Maestría en el programa EDL de la Universidad San Francisco de Quito.

---

## Licencia

Proyecto académico — uso educativo y de investigación. 
