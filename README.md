# Predicción inmobiliaria en Tokio — Proyecto integrador

**Inteligencia Artificial y Aprendizaje Automático I · Licenciatura en Ciencia de Datos · UCA · 2026**
Franco Bournissent · Camilo Jiménez · Manuel Lafosse

Proyecto completo sobre el registro público de transacciones inmobiliarias del MLIT de Japón (Prefectura de
Tokio, 2005–2025): análisis exploratorio, regresión del precio, clasificación de la estructura del edificio y
despliegue de ambos modelos en una aplicación web.

- **App pública:** (https://trabajofinalia-i-tbqsjpo3dww4fotc6kv3kl.streamlit.app/)

## Contenido

| Archivo / carpeta | Qué es |
|---|---|
| `TP1_EDA_Tokyo.ipynb` | TP1 — Análisis exploratorio, limpieza e ingeniería de características |
| `TP2_Regresion_Tokyo.ipynb` | TP2 — Regresión del precio (Lineal, Random Forest, XGBoost) |
| `TP3_Clasificacion_Tokyo.ipynb` | TP3 — Clasificación de la estructura, ensambles y clustering |
| `tokyo-app/` | TP4 — Aplicación Streamlit, modelos serializados y script de entrenamiento ([README](tokyo-app/README.md)) |
| `TP4_Paper_Tokio.pdf` / `.docx` | Artículo científico (PDF y Word) |
| `Tokyo_20053_20253_en.csv.xls` | Dataset crudo del MLIT (CSV en Windows-1252) |
| `outputs/processed/tokyo_tp1_procesado.parquet` | Dataset limpio generado por el TP1 |
| `capturas_app/` | Capturas de la aplicación |
| `REVISION_Y_CAMBIOS.md` | Revisión del proyecto contra las consignas y resultados actualizados |

## Resultados principales

| Tarea | Mejor modelo | Métrica (test) |
|---|---|---|
| Regresión del precio | XGBoost sobre log(1 + precio) | R² (log) 0,875 · error porcentual mediano 13,5% |
| Clasificación de la estructura (5 clases, desbalance 65,6 : 1) | XGBoost con pesos balanceados | F1 macro 0,616 · ROC-AUC 0,943 |

## Reproducir

Requiere Python 3.11 o 3.12.

```bash
pip install -r tokyo-app/requirements.txt jupyter nbconvert seaborn scipy
```

Ejecutar los notebooks **en orden** desde esta carpeta (TP1 genera el dataset que usan TP2, TP3 y la app):

```bash
jupyter nbconvert --to notebook --execute --inplace TP1_EDA_Tokyo.ipynb
jupyter nbconvert --to notebook --execute --inplace TP2_Regresion_Tokyo.ipynb   # ~70 min (Random Forest)
jupyter nbconvert --to notebook --execute --inplace TP3_Clasificacion_Tokyo.ipynb   # ~25 min con GPU
```

Para la app, ver [tokyo-app/README.md](tokyo-app/README.md). En Streamlit Community Cloud el archivo
principal es `tokyo-app/app.py`.
