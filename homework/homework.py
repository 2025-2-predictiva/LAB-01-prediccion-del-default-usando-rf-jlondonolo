# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default". (Ready)
# - Remueva la columna "ID". (Ready)
# - Elimine los registros con informacion no disponible. (Ready)
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others". (Ready)
# - Renombre la columna "default payment next month" a "default" (Ready)
# - Remueva la columna "ID". (Ready)
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Ajusta un modelo de bosques aleatorios (rando forest).
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#

# Cargado de modulos

import gzip
import pickle
import os
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import balanced_accuracy_score, recall_score, f1_score, precision_score, confusion_matrix
from sklearn.model_selection import GridSearchCV

# Cargado de datos

dataTrain0 = pd.read_csv("../files/input/train_data.csv.zip", compression="zip")
dataTest0 = pd.read_csv("../files/input/test_data.csv.zip", compression="zip")

def clean_data(df):
    df_copy = df.copy()
    
    # Lista de columnas donde se eliminarán los registros con valor 0 para ser eliminadas
    cols_to_clean_zeros = ["SEX", "EDUCATION", "MARRIAGE"]
    
    # 1. Renombrar y eliminar columnas
    if "default payment next month" in df_copy.columns:
        df_copy.rename(columns={"default payment next month": "default"}, inplace=True)
    if "ID" in df_copy.columns:
        df_copy.drop("ID", axis=1, inplace=True)
        
    # 2. Eliminar NaNs
    df_copy.dropna(inplace=True)

    # 3. Eliminar registros con ceros en las columnas especificadas
    for col in cols_to_clean_zeros:
        if col in df_copy.columns:
            # Asegurar que la columna sea numérica para la comparación
            df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce')
            df_copy = df_copy[df_copy[col] != 0]

    # 4. Recategorizar EDUCATION: valores 5 y 6 se agrupan en 4 (others)
    if "EDUCATION" in df_copy.columns:
        df_copy["EDUCATION"] = df_copy["EDUCATION"].replace([4, 5, 6], 3)
            
    return df_copy


dataTrain = clean_data(dataTrain0.copy())
dataTest = clean_data(dataTest0.copy())


# Division de los datasets

def DivData(Datos):
    y = Datos["default"]
    x = Datos.drop("default", axis=1)
    return x, y
x_train, y_train = DivData(dataTrain)
x_test, y_test = DivData(dataTest)


# Crear el pipeline
VariablesCat = x_train.select_dtypes(include=["object"]).columns.tolist()

Transformador = ColumnTransformer(
    transformers=[
        # Aplicamos el OneHotEncoder directamente a las variables que ya son 'object' (string)
        ("onehot", OneHotEncoder(handle_unknown='ignore', sparse_output=False), VariablesCat)
    ],
    remainder="passthrough"
)

pipeline = Pipeline(
    steps=[
        ("Transformador", Transformador),
        ("RandomForest", RandomForestClassifier(random_state=42))
    ]
)

# Definir columnas categóricas explícitamente
VariablesCat = ["EDUCATION"]

# Codificador
Transformador = ColumnTransformer(
    transformers=[
        ("onehot", OneHotEncoder(handle_unknown='ignore', sparse_output=False), VariablesCat)
    ],
    remainder="passthrough"
)

pipeline = Pipeline(
    steps=[
        ("Transformador", Transformador),
        ("RandomForest", RandomForestClassifier(random_state=42))
    ]
)

param_grid = {
    # Parámetros del Random Forest
    'RandomForest__n_estimators': [200],  # Probar 100, 200 y 300 árboles
    'RandomForest__max_depth': [None],      # Probar profundidades de 10, 20, y sin límite
    'RandomForest__min_samples_leaf': [2],    # Probar el mínimo de muestras para ser un nodo hoja
    'RandomForest__min_samples_split': [5],      # Controla el grado de aleatoriedad del modelo.
    'RandomForest__max_features': ['sqrt']     # Ayuda a prevenir el sobreajuste.
}

grid_search = GridSearchCV(
    estimator=pipeline,         # Tu Pipeline completo
    param_grid=param_grid,      # La malla de parámetros
    scoring='balanced_accuracy',         # La métrica para evaluar (cámbiala si es necesario)
    cv=10,                       # Usar 5-fold Cross-Validation (puedes usar 10 si quieres)
    verbose=1,                  # Mostrar el progreso
    n_jobs=-1                   # Usar todos los núcleos disponibles
)

grid_search.fit(x_train, y_train) 


os.makedirs("../files/models/", exist_ok=True)

ruta = "../files/models/model.pkl.gz"

with gzip.open(ruta, 'wb') as f:
    pickle.dump(grid_search, f)



def PrecisionMetrics(x, y, dataset_name):

    y_fit = grid_search.predict(x)

    precision = precision_score(y_true=y, y_pred=y_fit)
    balanced = balanced_accuracy_score(y_true=y, y_pred=y_fit)
    recall = recall_score(y_true=y, y_pred=y_fit)
    f1 = f1_score(y_true=y, y_pred=y_fit)

    return {
        'type': 'metrics', # Añadido 'type' para que coincida con la estructura del test
        'dataset': dataset_name,
        'precision': round(precision, 4),        # Redondeamos a 3 decimales
        'balanced_accuracy': round(balanced, 4), # para una mejor comparación
        'recall': round(recall, 4),
        'f1_score': round(f1, 4)
    }


def PrecisionMetrics(x, y, dataset_name):

    y_fit = grid_search.predict(x)

    precision = precision_score(y_true=y, y_pred=y_fit)
    balanced = balanced_accuracy_score(y_true=y, y_pred=y_fit)
    recall = recall_score(y_true=y, y_pred=y_fit)
    f1 = f1_score(y_true=y, y_pred=y_fit)

    return {
        'type': 'metrics', # Añadido 'type' para que coincida con la estructura del test
        'dataset': dataset_name,
        'precision': round(precision, 4),        # Redondeamos a 3 decimales
        'balanced_accuracy': round(balanced, 4), # para una mejor comparación
        'recall': round(recall, 4),
        'f1_score': round(f1, 4)
    }


def CM_Metrics(x, y, dataset_name, grid_search_obj):
    """Calcula y formatea la matriz de confusión (CM)."""
    
    y_pred = grid_search_obj.predict(x)
    # Calcula la matriz de confusión: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y, y_pred)
    
    # Extrae los valores
    TN = int(cm[0, 0])  # True Negative (true_0, predicted_0)
    TP = int(cm[1, 1])  # True Positive (true_1, predicted_1)
    
    return {
        'type': 'cm_matrix',
        'dataset': dataset_name,
        'true_0': {"predicted_0": TN, "predicted_1": None},
        'true_1': {"predicted_0": None, "predicted_1": TP},
    }


def CM_Metrics(x, y, dataset_name, grid_search_obj):
    """Calcula y formatea la matriz de confusión (CM)."""
    
    y_pred = grid_search_obj.predict(x)
    # Calcula la matriz de confusión: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y, y_pred)
    
    # Extrae los valores
    TN = int(cm[0, 0])  # True Negative (true_0, predicted_0)
    TP = int(cm[1, 1])  # True Positive (true_1, predicted_1)
    
    return {
        'type': 'cm_matrix',
        'dataset': dataset_name,
        'true_0': {"predicted_0": TN, "predicted_1": None},
        'true_1': {"predicted_0": None, "predicted_1": TP},
    }


# Guardado de las metricas

dir = "../files/output/"

archivo = os.path.join(dir, "metrics.json")

os.makedirs(dir, exist_ok=True)

all_metrics = [metrics_train, metrics_test, CM_train, CM_test]

with open(archivo, "w", encoding="utf-8") as file:
    for metric_dict in all_metrics:
        json_line = json.dumps(metric_dict)
        file.write(json_line + "\n")