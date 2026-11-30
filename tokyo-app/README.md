# Estimador inmobiliario de Tokio — TP4

Aplicación web del proyecto integrador de **Inteligencia Artificial y Aprendizaje Automático I**
(UCA · Lic. en Ciencia de Datos · 2026). Grupo: Franco Bournissent, Camilo Jiménez, Manuel Lafosse.

- **App pública:** https://trabajofinalia-i-tbqsjpo3dww4fotc6kv3kl.streamlit.app/
- **Repositorio:** https://github.com/cjimenezmolano/Trabajo_Final_IA-I

Despliega los dos modelos entrenados sobre el registro de transacciones inmobiliarias del **MLIT
(Prefectura de Tokio, 2005–2025, 343.957 operaciones)**:

| Modelo | Origen | Qué predice | Algoritmo |
|---|---|---|---|
| **Regresión** | TP2 | Precio total de la operación (¥) | XGBoost sobre log(1 + precio) |
| **Clasificación** | TP3 | Estructura principal del edificio (W / S / RC / SRC / Otros) | XGBoost con pesos de clase balanceados |

Un usuario **sin conocimientos de programación** completa el formulario y obtiene el precio estimado con un
rango probable, o la estructura más probable con la probabilidad de cada clase.

---

## Estructura

```
tokyo-app/
├── app.py                 # Aplicación Streamlit
├── entrenar_modelos.py    # Regenera los .joblib + metadatos desde el dataset del TP1
├── requirements.txt       # Dependencias (versiones fijadas para poder cargar los .joblib)
├── .streamlit/config.toml # Tema visual
├── data/                  # (local) tokyo_tp1_procesado.parquet — lo genera el notebook del TP1
└── outputs/models/        # Artefactos serializados que usa la app (se suben al repo)
    ├── tp2_mejor_regresor.joblib
    ├── tp3_mejor_clasificador.joblib
    └── app_metadata.joblib
```

## Ejecución local

Requiere **Python 3.11 o 3.12**.

```bash
git clone <URL-del-repo>
cd tokyo-app
pip install -r requirements.txt
streamlit run app.py          # abre http://localhost:8501
```

Los modelos ya entrenados están en `outputs/models/`. Para **regenerarlos** (≈5 min):

1. Ejecutar el notebook `TP1_EDA_Tokyo.ipynb`, que escribe `data/tokyo_tp1_procesado.parquet`.
2. `python entrenar_modelos.py`

`entrenar_modelos.py` replica el preprocesamiento y los hiperparámetros finales de los notebooks del TP2 y TP3,
evalúa cada modelo en un 20% de prueba (para guardar las métricas, el desvío de los residuos y el recall por
clase que muestra la app) y luego los reentrena con todo el dataset.

## Despliegue (Streamlit Community Cloud)

1. Subir esta carpeta a un repositorio **público** de GitHub, **incluyendo** `outputs/models/*.joblib`
   (el dataset no hace falta).
2. En [share.streamlit.io](https://share.streamlit.io) → *Create app* → elegir el repo, la rama y `app.py`.
   En *Advanced settings* seleccionar **Python 3.12**.
3. *Deploy*: la plataforma instala `requirements.txt` y publica la URL.

## Funcionalidades

- **Interfaz minimalista:** un formulario corto con los datos principales; el resto (estación, barrio,
  zonificación, edificabilidad, calle) queda en *Opciones avanzadas* con valores por defecto razonables.
- **Dos modelos en una app** (pestañas *Precio* y *Estructura*) + pestañas *Carga masiva* y *Acerca de*
  (métricas y limitaciones).
- **Formulario guiado:** las estaciones, barrios y zonificaciones se filtran según el ward elegido, y los
  coeficientes de edificabilidad se **precargan con la mediana** del ward + zonificación.
- **Validación de entradas:** rangos acotados en todos los campos, año de construcción ≤ año de operación,
  ratio construido plausible, avisos de valores censurados (2.000 m²) y de extrapolación (> p99).
- **Salida comprensible:** precio en ¥ (y US$), **rango probable ≈68% y ≈90%** construido con el desvío de los
  residuos del modelo, precio por m² comparado con la mediana del ward, probabilidad por estructura comparada
  con su frecuencia en el mercado y advertencia si la clase predicha tiene bajo recall.
- **Contexto:** un único gráfico con la distribución histórica de precios del ward y la estimación marcada;
  las probabilidades por estructura se muestran en una tabla con barras.
- **Explicabilidad:** se indican las variables más influyentes de cada modelo (importancia por permutación).
- **Carga masiva:** CSV con muchos inmuebles → estimaciones descargables.
- **Monitoreo básico:** registro opcional de predicciones en `logs/predicciones.csv` (para analizar uso y deriva).

## Limitaciones

- Estima a partir de **patrones históricos autoreportados**; es orientativa, no una tasación oficial.
- No conoce estado de conservación, calidad constructiva, piso, vista ni condiciones de la negociación.
- Menor confiabilidad en el segmento corporativo/de lujo, en islas y municipios con pocas operaciones, y fuera
  de los rangos observados.
- Requiere reentrenamiento periódico (el MLIT publica datos trimestrales y los precios tienen tendencia).

## Reproducibilidad

Semilla fija (`RANDOM_STATE = 42`) en todo el proyecto. Los notebooks del TP1, TP2 y TP3 (carpeta superior)
generan el dataset y documentan la comparación de modelos; este repositorio contiene lo necesario para
desplegar y regenerar los artefactos.
