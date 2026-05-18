# # Sistema de Alerta Temprana - Deserción Escolar Ecuador
# ## Proyecto con Pipelines de Sklearn
# 
# **Autora:** Janeth Cristina Castillo Jara  
# **Programa:** EDL - Beca GLM, Cohorte 11 - Universidad San Francisco de Quito  
# **Fecha:** 2025
# 
# ---
# 
# #
# 
# ### Contenido
# | # | Sección |
# |---|---|
# | 1 | Librerías |
# | 2 | Carga y EDA |
# | 3 | Preparación de Datos |
# | 4 | Preprocesamiento |
# | 5 | Modelado |
# | 6 | Entrenamiento y Evaluación |
# | 7 | Comparación Estadística |
# | 8 | Visualizaciones |
# | 9 | Conclusiones |
# 
# ### Prompts usados (Claude AI - claude.ai)
# ```python
# # Prompt 1: generar dataset 500k, 3% abandono, variables: calificacion anual,
# #   materias reprobadas, inasistencia, reportes disciplinarios, zona, grado,
# #   edad cronologica, edad esperada, sexo, repeticion previa,
# #   inseguridad_violencia_plantel (binaria), nacionalidad, indice_pobreza (Q1-Q5)
# # Prompt 2: EDA hasta comparacion de 2 modelos con analisis de resultados
# ```
# 

# Contexto y motivación del problema. 
# La deserción escolar en el nivel secundario constituye uno de los desafíos más críticos del sistema educativo ecuatoriano. Según datos del Ministerio de Educación del (MINEDUC)cercadel4%. de los estudiantes matriculados en instituciones fiscales abandona el sistema educativo antes de completar el bachillerato. Este fenómeno no es uniforme: afecta de forma desproporcionada a estudiantes de zonas rurales, amazónicas y a quienes presentan condiciones de vulnerabilidad socioeconómica, configurando un ciclo de exclusión que limita la movilidad social de los jóvenes ecuato

# El avance de las técnicas de aprendizaje automático (machine learning) abre una oportunidad sin precedentes para transformar este paradigma reactivo en uno preventivo. Los modelos de clasificación supervisada permiten analizar patrones de estudiantes _calificaciones, asistencia, comportamiento, contexto institucional_ identificar combinaciones de variables asociadas a un riesgo elevado de abandono, antes de que este se materialic

# Diseñar, implementar y evaluar un modelo de aprendizaje automático que permita predecir el riesgo de deserción escolar en estudiantes de educación secundaria fiscal del Ecuador, con el fin de facilitar intervenciones preventivas oportunas.

# ## Sección 1 - Importaciones y Configuración Global

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder, OrdinalEncoder,
    LabelEncoder
)
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.model_selection import (
    train_test_split, RepeatedStratifiedKFold,
    GridSearchCV, cross_val_score, cross_validate,
    learning_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, f1_score, precision_score, recall_score
)
from sklearn.manifold import TSNE
from scipy.stats import wilcoxon


# Configuración visual
C1, C2 = '#1F4E79', '#C00000'
CMAP = ['#1F4E79','#C00000','#2E74B5','#E36C09','#375623','#7030A0','#833C00','#595959']
sns.set_style('whitegrid')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})

import sklearn
print(f'pandas {pd.__version__} | numpy {np.__version__} | sklearn {sklearn.__version__}')
print('✓ Librerías cargadas correctamente')

# ## Sección 2 - Carga y Análisis Exploratorio

# Cargar datos
df = pd.read_excel('datos_desercion_fiscal_v2_500k.xlsx')

print(f'Dimensiones: {df.shape[0]:,} filas × {df.shape[1]} columnas')
print(f'\nTipos de datos:\n{df.dtypes}')
print(f'\nValores nulos: {df.isnull().sum().sum()} (Dataset completo)')
print(f'\nDistribución de abandono:')
print(df['abandono'].value_counts())


print('_______________________________________________________________________')
print(f'\nTasa de abandono: {df["abandono"].mean()*100:.2f}%')
print('_______________________________________________________________________')



# Estadísticas descriptivas
print('Estadísticas descriptivas (variables numéricas):')
df.describe().round(2)

df['extraedad'] = df['edad_cronologica'] - df['edad_esperada']

conteo = df['abandono'].value_counts()
tasa   = df['abandono'].mean() * 100
print(f'Distribucion abandono:')
print(conteo)
print(f'\nTasa de abandono: {tasa:.2f}%')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Fig 1. Distribucion Variable Objetivo - abandono', fontweight='bold', fontsize=13)
labels = ['No abandona (0)', 'Abandona (1)']
axes[0].bar(labels, conteo.values, color=[C1, C2], edgecolor='white', width=0.5)
for i, v in enumerate(conteo.values):
    axes[0].text(i, v+3000, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', fontsize=11, fontweight='bold')
axes[0].set_title('Conteo absoluto'); axes[0].set_ylim(0, conteo.max()*1.15)
axes[1].pie(conteo.values, labels=labels, colors=[C1,C2],
            autopct='%1.1f%%', startangle=90, textprops={'fontsize':11})
axes[1].set_title('Proporción')
plt.tight_layout(); plt.savefig('fig1_objetivo.png', dpi=150, bbox_inches='tight'); plt.show()

for col in ['sexo','grado','zona_geografica','nacionalidad','indice_pobreza']:
    le = LabelEncoder()
    df[col+'_cod'] = le.fit_transform(df[col])

cat_vars = ['sexo','grado','zona_geografica','nacionalidad','indice_pobreza','inseguridad_violencia_plantel']
orden_quintil = ['Q1','Q2','Q3','Q4','Q5']

fig, axes = plt.subplots(2, 3, figsize=(20, 10))
fig.suptitle('Fig 3. Tasa de Abandono (%) por Variable Categorica', fontweight='bold', fontsize=13)
axes = axes.flatten()

for i, var in enumerate(cat_vars):
    tasa = df.groupby(var)['abandono'].mean().sort_values(ascending=False) * 100
    if var == 'indice_pobreza':
        tasa = tasa.reindex(orden_quintil)
    bars = axes[i].bar(range(len(tasa)), tasa.values,
                       color=[CMAP[j%len(CMAP)] for j in range(len(tasa))], edgecolor='white')
    axes[i].set_xticks(range(len(tasa)))
    axes[i].set_xticklabels(tasa.index, rotation=30, ha='right', fontsize=9)
    axes[i].set_title(var.replace('_',' ').title(), fontsize=11)
    if i%3==0: axes[i].set_ylabel('Tasa abandono (%)')
    axes[i].set_ylim(0, tasa.max()*1.30)
    for bar, val in zip(bars, tasa.values):
        axes[i].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                     f'{val:.1f}%', ha='center', fontsize=8, fontweight='bold')

plt.tight_layout(); plt.savefig('fig3_categoricas.png', dpi=150, bbox_inches='tight'); plt.show()

print('ANALISIS DE RESULTADOS:')
tz = (df.groupby('zona_geografica')['abandono'].mean()*100).sort_values(ascending=False).round(2)
print(f'  Zona: {tz.to_dict()}')
tn = (df.groupby('nacionalidad')['abandono'].mean()*100).sort_values(ascending=False).round(2)
print(f'  Nacionalidad: {tn.to_dict()}')
tq = (df.groupby('indice_pobreza')['abandono'].mean()*100).reindex(orden_quintil).round(2)
print(f'  Quintil pobreza: {tq.to_dict()}')
ti = (df.groupby('inseguridad_violencia_plantel')['abandono'].mean()*100).round(2)
print(f'  Inseguridad: {ti.to_dict()}')
print('  -> Zona amazonica y Q1 concentran mayor riesgo [9][10]')
print('  -> Venezolanos con mayor tasa que ecuatorianos (migrantes vulnerables)')
print('  -> Inseguridad en plantel duplica la tasa de abandono')

vars_corr = ['calificacion_anual','materias_reprobadas','inasistencia_anual_pct',
             'reportes_disciplinarios','extraedad','indice_pobreza_cod',
             'inseguridad_violencia_plantel','repeticion_previa','abandono']
corr = df[vars_corr].corr()

fig, ax = plt.subplots(figsize=(11, 9))
fig.suptitle('Fig 4. Matriz de Correlacion de Pearson', fontweight='bold', fontsize=13)
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, ax=ax, square=True, linewidths=0.5, cbar_kws={'shrink':0.8})
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=9)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
plt.tight_layout(); plt.savefig('fig4_correlacion.png', dpi=150, bbox_inches='tight'); plt.show()

print('Correlaciones con abandono (ordenadas):')
print(corr['abandono'].drop('abandono').sort_values().round(3).to_string())
print('\n  -> inasistencia_anual_pct: correlacion positiva mas alta')
print('  -> calificacion_anual: correlacion negativa mas fuerte')
print('  -> inseguridad: correlacion positiva moderada confirmada')

# ## Sección 3 - Preparación de Datos

# Separar features y target
X = df.drop(['id_estudiante', 'abandono'], axis=1)
y = df['abandono']

# Identificar tipos de variables
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

print(f'Variables numéricas ({len(numeric_features)}): {numeric_features}')
print(f'\nVariables categóricas ({len(categorical_features)}): {categorical_features}')

# Split train-test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f'\nTrain: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}')
print(f'Tasa abandono Train: {y_train.mean()*100:.2f}% | Test: {y_test.mean()*100:.2f}%')

# ## Sección 4 - Preprocesamiento

# Definir transformadores para variables numéricas y categóricas
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

# Combinar transformadores
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough'
)

print('✓ Preprocessor configurado')
print(f'  - Numéricas: StandardScaler')
print(f'  - Categóricas: OneHotEncoder')

# ## Sección 5 - Modelado (solo pipeline)

# Pipeline 1: Logistic Regression
lr_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('feature_selection', SelectKBest(f_classif, k=15)),
    ('classifier', LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    ))
])

# Pipeline 2: Random Forest
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        max_depth=15
    ))
])

print('✓ Pipelines de modelado configurados')
print('  - Pipeline LR: Preprocessor → Feature Selection → LogisticRegression')
print('  - Pipeline RF: Preprocessor → RandomForest')

# ## Sección 6 - Entrenamiento y Evaluación

# Parámetros para GridSearchCV
param_grid_lr = {
    'feature_selection__k': [10, 15, 20],
    'classifier__C': [0.1, 1, 10],
    'classifier__penalty': ['l2']
}

param_grid_rf = {
    'classifier__n_estimators': [50, 100, 150],
    'classifier__max_depth': [10, 15, 20],
    'classifier__min_samples_split': [5, 10]
}

# GridSearchCV para LR
print('Optimizando Logistic Regression...')
gs_lr = GridSearchCV(
    lr_pipeline,
    param_grid_lr,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)
gs_lr.fit(X_train, y_train)
print(f'✓ Mejor ROC-AUC LR: {gs_lr.best_score_:.4f}')
print(f'  Mejores parámetros: {gs_lr.best_params_}')

# GridSearchCV para RF
print('\nOptimizando Random Forest...')
gs_rf = GridSearchCV(
    rf_pipeline,
    param_grid_rf,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)
gs_rf.fit(X_train, y_train)
print(f'✓ Mejor ROC-AUC RF: {gs_rf.best_score_:.4f}')
print(f'  Mejores parámetros: {gs_rf.best_params_}')

# Evaluación en test set
y_pred_lr = gs_lr.predict(X_test)
y_pred_proba_lr = gs_lr.predict_proba(X_test)[:, 1]

y_pred_rf = gs_rf.predict(X_test)
y_pred_proba_rf = gs_rf.predict_proba(X_test)[:, 1]

# Métricas
metrics_lr = {
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_lr),
    'F1-Score': f1_score(y_test, y_pred_lr),
    'Precision': precision_score(y_test, y_pred_lr),
    'Recall': recall_score(y_test, y_pred_lr)
}

metrics_rf = {
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_rf),
    'F1-Score': f1_score(y_test, y_pred_rf),
    'Precision': precision_score(y_test, y_pred_rf),
    'Recall': recall_score(y_test, y_pred_rf)
}

print('\n=== RESULTADOS EN TEST SET ===')
print('\nLogistic Regression:')
for metric, value in metrics_lr.items():
    print(f'  {metric}: {value:.4f}')

print('\nRandom Forest:')
for metric, value in metrics_rf.items():
    print(f'  {metric}: {value:.4f}')

# Reporte de clasificación
print('\n=== CLASSIFICATION REPORT - LOGISTIC REGRESSION ===')
print(classification_report(y_test, y_pred_lr, target_names=['No Abandono', 'Abandono']))

print('\n=== CLASSIFICATION REPORT - RANDOM FOREST ===')
print(classification_report(y_test, y_pred_rf, target_names=['No Abandono', 'Abandono']))

# ## Sección 7 - Comparación Estadística (Wilcoxon)

# Cross-validation scores para comparación
cv_scores_lr = cross_val_score(
    gs_lr.best_estimator_, X_train, y_train,
    cv=5, scoring='roc_auc'
)

cv_scores_rf = cross_val_score(
    gs_rf.best_estimator_, X_train, y_train,
    cv=5, scoring='roc_auc'
)

print('Cross-Validation ROC-AUC Scores:')
print(f'LR: {cv_scores_lr} (media: {cv_scores_lr.mean():.4f} ± {cv_scores_lr.std():.4f})')
print(f'RF: {cv_scores_rf} (media: {cv_scores_rf.mean():.4f} ± {cv_scores_rf.std():.4f})')

# Test de Wilcoxon
stat, p_value = wilcoxon(cv_scores_lr, cv_scores_rf)
print(f'\nTest de Wilcoxon:')
print(f'  Estadístico: {stat:.4f}')
print(f'  p-value: {p_value:.4f}')
if p_value < 0.05:
    print(f'  ✓ Diferencia significativa (p < 0.05)')
else:
    print(f'  ✗ No hay diferencia significativa (p ≥ 0.05)')

# ## Sección 8 - Visualizaciones

# Curvas ROC
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ROC LR
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
auc_lr = roc_auc_score(y_test, y_pred_proba_lr)
axes[0].plot(fpr_lr, tpr_lr, color=C1, lw=2, label=f'LR (AUC = {auc_lr:.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curve - Logistic Regression')
axes[0].legend()
axes[0].grid(alpha=0.3)

# ROC RF
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
auc_rf = roc_auc_score(y_test, y_pred_proba_rf)
axes[1].plot(fpr_rf, tpr_rf, color=C2, lw=2, label=f'RF (AUC = {auc_rf:.3f})')
axes[1].plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve - Random Forest')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# Matrices de confusión
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

cm_lr = confusion_matrix(y_test, y_pred_lr)
ConfusionMatrixDisplay(cm_lr, display_labels=['No Abandono', 'Abandono']).plot(ax=axes[0], cmap='Blues')
axes[0].set_title('Confusion Matrix - Logistic Regression')

cm_rf = confusion_matrix(y_test, y_pred_rf)
ConfusionMatrixDisplay(cm_rf, display_labels=['No Abandono', 'Abandono']).plot(ax=axes[1], cmap='Reds')
axes[1].set_title('Confusion Matrix - Random Forest')

plt.tight_layout()
plt.show()

# Comparación de métricas
metrics_comparison = pd.DataFrame({
    'Logistic Regression': metrics_lr,
    'Random Forest': metrics_rf
}).T

fig, ax = plt.subplots(figsize=(10, 5))
metrics_comparison.plot(kind='bar', ax=ax, color=[C1, C2, '#2E74B5', '#E36C09'])
ax.set_title('Comparación de Métricas de Desempeño', fontsize=14, fontweight='bold')
ax.set_ylabel('Score')
ax.set_xlabel('Modelo')
ax.set_ylim([0, 1])
ax.legend(loc='lower right')
ax.grid(alpha=0.3, axis='y')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Feature Importance (Random Forest)
# Obtener nombres de features después del preprocesamiento
feature_names = []

# Features numéricas
feature_names.extend(numeric_features)

# Features categóricas (después de OneHotEncoding)
cat_encoder = gs_rf.best_estimator_.named_steps['preprocessor'].named_transformers_['cat']
cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
feature_names.extend(cat_feature_names)

# Importancias
importances = gs_rf.best_estimator_.named_steps['classifier'].feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False).head(15)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(feature_importance_df['feature'], feature_importance_df['importance'], color=C2)
ax.set_xlabel('Importancia')
ax.set_title('Top 15 Features - Random Forest', fontsize=14, fontweight='bold')
ax.invert_yaxis()
plt.tight_layout()
plt.show()

print('\nTop 10 Features:')
print(feature_importance_df.head(10))

# ## Sección 9 - Conclusiones

print('\n' + '='*70)
print('CONCLUSIONES DEL ANÁLISIS')
print('='*70)

print(f'\n1. DESEMPEÑO DE MODELOS:')
print(f'   - Logistic Regression ROC-AUC: {metrics_lr["ROC-AUC"]:.4f}')
print(f'   - Random Forest ROC-AUC: {metrics_rf["ROC-AUC"]:.4f}')
print(f'   - Diferencia: {abs(metrics_rf["ROC-AUC"] - metrics_lr["ROC-AUC"]):.4f}')

mejor_modelo = 'Random Forest' if metrics_rf['ROC-AUC'] > metrics_lr['ROC-AUC'] else 'Logistic Regression'
print(f'   ✓ Mejor modelo: {mejor_modelo}')

print(f'\n2. SIGNIFICANCIA ESTADÍSTICA (Wilcoxon):')
print(f'   - p-value: {p_value:.4f}')
if p_value < 0.05:
    print(f'   ✓ Diferencia significativa entre modelos')
else:
    print(f'   ✗ No hay diferencia significativa entre modelos')

print(f'\n3. BALANCE PRECISIÓN-RECALL:')
print(f'   - LR F1-Score: {metrics_lr["F1-Score"]:.4f}')
print(f'   - RF F1-Score: {metrics_rf["F1-Score"]:.4f}')

print(f'\n4. CAPACIDAD DE DETECCIÓN (Recall):')
print(f'   - LR Recall: {metrics_lr["Recall"]:.4f} ({metrics_lr["Recall"]*100:.1f}% de abandonos detectados)')
print(f'   - RF Recall: {metrics_rf["Recall"]:.4f} ({metrics_rf["Recall"]*100:.1f}% de abandonos detectados)')

print(f'\n5. RECOMENDACIÓN:')
print(f'   ✓ Usar {mejor_modelo} para predicción de deserción escolar')
print(f'   ✓ Implementar sistema de alerta temprana basado en probabilidades')
print(f'   ✓ Monitorear desempeño en producción regularmente')

print('\n' + '='*70)
