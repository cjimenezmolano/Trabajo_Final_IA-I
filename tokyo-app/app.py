"""
app.py — Estimador inmobiliario de Tokio (TP4)
===================================================================
Aplicación Streamlit que despliega los dos modelos del proyecto integrador:

  1) REGRESIÓN (TP2): estima el precio total de una operación (¥) con XGBoost.
  2) CLASIFICACIÓN (TP3): predice la estructura principal del edificio
     (W / S / RC / SRC / Otros) con XGBoost ponderado por clase.

El usuario completa un formulario; la app arma el registro "crudo" con las mismas
columnas que el dataset del TP1, valida las entradas y delega TODO el
preprocesamiento en los Pipelines serializados (no se replica lógica de
transformación acá). Los artefactos se generan con `entrenar_modelos.py`.
===================================================================
"""
import os
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "outputs", "models")
LOG_PATH = os.path.join(BASE_DIR, "logs", "predicciones.csv")
NOMBRES_ESTRUCTURA = {"W": "Madera (W)", "S": "Acero (S)", "RC": "Hormigón armado (RC)",
                      "SRC": "Acero + hormigón (SRC)", "Otros": "Otros (acero liviano, bloque)"}
USOS = {"house": "Vivienda", "housing_complex": "Edificio de departamentos", "office": "Oficina",
        "shop": "Local comercial", "warehouse": "Depósito", "parking_lot": "Estacionamiento"}
ETIQUETAS = {"area_terreno_m2": "superficie del terreno", "area_construida_m2": "superficie construida",
             "ward": "ward", "anio_operacion": "año de la operación",
             "anio_construccion": "año de construcción", "antiguedad": "antigüedad",
             "distancia_estacion_min": "distancia a la estación", "Floor area ratio": "floor area ratio",
             "Building coverage ratio": "building coverage ratio", "City planning": "zonificación",
             "Total transaction value": "precio de la operación", "precio_m2": "precio por m²",
             "ratio_construido": "relación construido / terreno", "frente_m": "frente del lote",
             "frente_calle_ancho_m": "ancho de la calle", "zona": "zona", "estacion_freq": "estación",
             "district_freq": "barrio", "Frontage road : Type": "tipo de calle",
             "Frontage road : Direction": "orientación", "Land : Shape": "forma del lote",
             **{f"uso_{k}": f"uso ({v.lower()})" for k, v in USOS.items()}}

st.set_page_config(page_title="Estimador inmobiliario de Tokio", layout="centered")
st.markdown("""
<style>
  .block-container {padding-top: 2.5rem; max-width: 860px;}
  h1 {font-weight: 600; letter-spacing: -0.02em;}
  h3 {font-weight: 500;}
  [data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 500;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ carga de artefactos
@st.cache_resource
def cargar_artefactos():
    rutas = {k: os.path.join(MODEL_DIR, f) for k, f in
             [("reg", "tp2_mejor_regresor.joblib"), ("clf", "tp3_mejor_clasificador.joblib"),
              ("meta", "app_metadata.joblib")]}
    faltan = [p for p in rutas.values() if not os.path.exists(p)]
    if faltan:
        return None, faltan
    return {k: joblib.load(p) for k, p in rutas.items()}, []


art, faltan = cargar_artefactos()
if faltan:
    st.error("No se encontraron los artefactos del modelo:\n\n" + "\n".join(f"- `{f}`" for f in faltan)
             + "\n\nGeneralos con `python entrenar_modelos.py`.")
    st.stop()
REG, CLF, META = art["reg"], art["clf"], art["meta"]


def rango(col, clave, defecto):
    return META["numericas"].get(col, {}).get(clave, defecto)


def opciones(col):
    return META["categoricas"][col]["valores"]


def idx(lista, valor):
    return lista.index(valor) if valor in lista else 0


def lista_importancia(imp_dict, n=5):
    nombres = [ETIQUETAS.get(k, k) for k in list(imp_dict)[:n]]
    return ", ".join(nombres[:-1]) + " y " + nombres[-1]


def registrar(tipo, entrada, salida):
    """Monitoreo básico: guarda cada predicción para analizar uso y deriva (model drift)."""
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        fila = pd.DataFrame([{"timestamp": datetime.now().isoformat(timespec="seconds"), "tipo": tipo,
                              **{k: entrada[k] for k in ("ward", "area_terreno_m2", "area_construida_m2",
                                                         "anio_operacion", "distancia_estacion_min")},
                              "salida": salida}])
        fila.to_csv(LOG_PATH, mode="a", header=not os.path.exists(LOG_PATH), index=False)
    except OSError:
        pass   # en hosting de solo lectura no se registra, sin romper la app


# ================================================================== encabezado
st.title("Estimador inmobiliario de Tokio")
st.write(
    f"Estimación del precio de una operación inmobiliaria y de la estructura del edificio en la Prefectura de "
    f"Tokio, a partir de {META['n_operaciones']:,} operaciones publicadas por el MLIT ({META['periodo'][0]}–"
    f"{META['periodo'][1]})."
)
st.caption("IA y Aprendizaje Automático I · UCA 2026 · Bournissent, Jiménez, Lafosse")

# ================================================================== formulario
st.subheader("Inmueble")
c1, c2 = st.columns(2)
wards = opciones("ward")
ward = c1.selectbox("Ward / municipio", wards, index=idx(wards, "Setagaya"))
tipo = c2.selectbox("Tipo de operación", ["Terreno + edificio", "Solo terreno"])
hay_edificio = tipo == "Terreno + edificio"

c1, c2 = st.columns(2)
area_terreno = c1.number_input("Superficie del terreno (m²)", min_value=10.0, max_value=2000.0,
                               value=float(rango("area_terreno_m2", "mediana", 110)), step=5.0,
                               help="El MLIT censura los lotes en 2.000 m².")
distancia = c2.number_input("Distancia a la estación (min a pie)", 0, 120,
                            int(rango("distancia_estacion_min", "mediana", 10)))

c1, c2, c3 = st.columns(3)
anio_constr = c1.number_input("Año de construcción", 1945, 2026, 2015, disabled=not hay_edificio)
area_constr = c2.number_input("Superficie construida (m²)", 10.0, 2000.0,
                              float(rango("area_construida_m2", "mediana", 95)), 5.0, disabled=not hay_edificio)
anio_op = c3.number_input("Año de la operación", 2005, 2026, 2025)
usos_sel = st.multiselect("Uso", list(USOS), default=["house"] if hay_edificio else [],
                          format_func=USOS.get, disabled=not hay_edificio)

with st.expander("Opciones avanzadas"):
    a1, a2 = st.columns(2)
    estacion = a1.selectbox("Estación más cercana", META["estaciones_por_ward"].get(ward, ["Otros"]))
    district = a2.selectbox("Barrio", META["district_por_ward"].get(ward, ["Otros"]))
    planning = a1.selectbox("Zonificación", META["zonificacion_por_ward"].get(ward, opciones("City planning")))
    zona = a2.selectbox("Zona", opciones("zona"), index=idx(opciones("zona"), META["zona_por_ward"].get(ward)))
    edif = META["edificabilidad"].get(f"{ward}||{planning}", {})
    bcr = a1.number_input("Building coverage ratio (%)", 10.0, 100.0,
                          float(edif.get("Building coverage ratio", 60.0)), 10.0,
                          help="Por defecto, la mediana del ward y la zonificación elegidos.")
    far = a2.number_input("Floor area ratio (%)", 10.0, 1500.0, float(edif.get("Floor area ratio", 200.0)), 10.0,
                          help="Por defecto, la mediana del ward y la zonificación elegidos.")
    frente = a1.number_input("Frente del lote (m)", 0.5, 50.0, float(rango("frente_m", "mediana", 8.0)), 0.5)
    calle_ancho = a2.number_input("Ancho de la calle (m)", 1.0, 100.0,
                                  float(rango("frente_calle_ancho_m", "mediana", 5.0)), 0.5)
    forma = a1.selectbox("Forma del lote", opciones("Land : Shape"),
                         index=idx(opciones("Land : Shape"), META["categoricas"]["Land : Shape"]["moda"]))
    calle_tipo = a2.selectbox("Tipo de calle", opciones("Frontage road : Type"),
                              index=idx(opciones("Frontage road : Type"),
                                        META["categoricas"]["Frontage road : Type"]["moda"]))
    calle_dir = a1.selectbox("Orientación", opciones("Frontage road : Direction"),
                             index=idx(opciones("Frontage road : Direction"),
                                       META["categoricas"]["Frontage road : Direction"]["moda"]))
    trimestre = a2.selectbox("Trimestre", [1, 2, 3, 4], index=1)

# ------------------------------------------------------------------ validación
errores, avisos = [], []
ratio = area_constr / area_terreno if hay_edificio else 0.0
if hay_edificio and anio_constr > anio_op:
    errores.append("El año de construcción no puede ser posterior al de la operación.")
if hay_edificio and ratio > 30:
    errores.append("La superficie construida es implausible respecto del terreno (más de 30 veces).")
if hay_edificio and ratio * 100 > far * 1.5 and ratio > 2:
    avisos.append(f"La superficie construida ({ratio:.1f} veces el terreno) excede lo que permite el floor area "
                  f"ratio ({far:.0f}%).")
if area_terreno >= 2000 or (hay_edificio and area_constr >= 2000):
    avisos.append("Superficie en el tope censurado del MLIT (2.000 m²): el modelo no distingue tamaños mayores.")
elif area_terreno > rango("area_terreno_m2", "p99", 2000):
    avisos.append("Superficie mayor que el 99% de las operaciones históricas: la estimación es menos confiable.")
if not hay_edificio:
    usos_sel = []

registro = {
    "ward": ward, "district_freq": META["district_freq"].get(district, META["district_freq"]["Otros"]),
    "estacion_freq": META["estacion_freq"].get(estacion, META["estacion_freq"]["Otros"]),
    "distancia_estacion_min": float(distancia),
    "Type": "Residential Land(Land and Building)" if hay_edificio else "Residential Land(Land Only)",
    "zona": zona, "City planning": planning, "Land : Shape": forma,
    "Frontage road : Direction": calle_dir, "Frontage road : Type": calle_tipo,
    "Building coverage ratio": bcr, "Floor area ratio": far, "frente_calle_ancho_m": calle_ancho,
    "anio_operacion": anio_op, "trimestre_operacion": trimestre,
    "anio_construccion": float(anio_constr) if hay_edificio else np.nan,
    "antiguedad": float(anio_op - anio_constr) if hay_edificio else np.nan,
    "antes_de_guerra": int(hay_edificio and anio_constr <= 1945), "antiguedad_inconsistente": 0,
    "area_terreno_m2": area_terreno, "area_terreno_capada": int(area_terreno >= 2000),
    "area_construida_m2": area_constr if hay_edificio else 0.0,
    "area_construida_capada": int(hay_edificio and area_constr >= 2000),
    "frente_m": frente, "frente_capado": int(frente >= 50), "ratio_construido": ratio,
    **{f"uso_{u}": int(u in usos_sel) for u in USOS},
    "sin_edificio": int(not hay_edificio), "tiene_nota_transaccion": 0, "precio_contrato": 0,
}

st.divider()
if errores:
    for e in errores:
        st.error(e)
    st.stop()
for a in avisos:
    st.warning(a)


def predecir_precio(df_reg):
    return REG["pipeline"].predict(df_reg[REG["columnas"]])


log_pred = float(predecir_precio(pd.DataFrame([registro]))[0])
precio_est = float(np.expm1(log_pred))

# ================================================================== resultados
tab_p, tab_e, tab_lote, tab_info = st.tabs(["Precio", "Estructura", "Carga masiva", "Acerca de"])

# ------------------------------------------------------------------ PRECIO
with tab_p:
    sd = REG["residuo_std_log"]
    lo68, hi68 = np.expm1(log_pred - sd), np.expm1(log_pred + sd)
    lo90, hi90 = np.expm1(log_pred - 1.645 * sd), np.expm1(log_pred + 1.645 * sd)
    m1, m2 = st.columns(2)
    m1.metric("Precio estimado", f"¥{precio_est/1e6:,.1f} M",
              help=f"¥{precio_est:,.0f} (≈ US$ {precio_est/150:,.0f})")
    m2.metric("Rango probable", f"¥{lo68/1e6:,.1f} – {hi68/1e6:,.1f} M")
    pm2 = precio_est / area_terreno
    dif = (pm2 / META["precio_m2_ward"][ward] - 1) * 100
    st.write(f"¥{pm2:,.0f} por m² de terreno, {abs(dif):.0f}% {'por encima' if dif >= 0 else 'por debajo'} "
             f"de la mediana de {ward}.")
    st.caption(f"El rango probable cubre aproximadamente el 68% de los casos; el rango amplio (≈90%) va de "
               f"¥{lo90/1e6:,.1f} M a ¥{hi90/1e6:,.1f} M. Se calcula con el error del modelo en datos de prueba.")
    if precio_est > META["precio_stats"]["p99"]:
        st.warning("La estimación cae en el 1% más caro del mercado, donde el modelo es menos preciso.")

    # Única visualización: ubicación de la estimación en la distribución histórica del ward.
    datos = META["precio_ward"][ward]
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.hist(datos, bins=40, color="#d0d0d0")
    ax.axvspan(np.log10(lo68), np.log10(hi68), color="#222222", alpha=0.08)
    ax.axvline(np.log10(precio_est), color="#222222", lw=1.5)
    ticks = [t for t in range(5, 12) if datos.min() - 0.3 <= t <= max(datos.max(), np.log10(hi68)) + 0.3]
    ax.set_xticks(ticks, [f"¥{10**t/1e6:,.0f} M" if t >= 6 else f"¥{10**t/1e6:,.1f} M" for t in ticks], fontsize=8)
    ax.set_yticks([])
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#555555")
    fig.tight_layout()
    st.pyplot(fig)
    pct_w = (datos < np.log10(precio_est)).mean() * 100
    st.caption(f"Operaciones históricas en {ward} (escala logarítmica); la línea marca la estimación, que supera "
               f"al {pct_w:.0f}% de ellas. Variables más influyentes en el precio: "
               f"{lista_importancia(META['importancias_reg'])}.")
    if st.button("Guardar en el registro", key="log_p", type="tertiary"):
        registrar("precio", registro, precio_est)
        st.caption("Guardado.")

# ------------------------------------------------------------------ ESTRUCTURA
with tab_e:
    if not hay_edificio:
        st.write("La operación es solo terreno: no hay edificio para clasificar.")
    else:
        usar_estimado = st.checkbox("Usar el precio estimado (si no se conoce el real)", value=True)
        precio_clf = precio_est if usar_estimado else st.number_input(
            "Precio de la operación (¥)", min_value=100_000.0, max_value=2e11, value=float(round(precio_est, -6)),
            step=1_000_000.0, format="%.0f")
        reg_c = {**registro, "Total transaction value": precio_clf, "precio_m2": precio_clf / area_terreno}
        proba = CLF["pipeline"].predict_proba(pd.DataFrame([reg_c])[CLF["columnas"]])[0]
        clases = CLF["clases"]
        k = int(np.argmax(proba))
        pred = clases[k]
        recall = CLF["metricas_test"]["recall"][pred]
        st.metric("Estructura más probable", NOMBRES_ESTRUCTURA[pred])
        tabla = pd.DataFrame({"Estructura": [NOMBRES_ESTRUCTURA[c] for c in clases],
                              "Probabilidad": proba * 100,
                              "Frecuencia en el mercado": [CLF["distribucion"][c] * 100 for c in clases]}) \
            .sort_values("Probabilidad", ascending=False)
        st.dataframe(tabla, hide_index=True, use_container_width=True,
                     column_config={"Probabilidad": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                                                    max_value=100),
                                    "Frecuencia en el mercado": st.column_config.NumberColumn(format="%.1f%%")})
        st.caption(f"En datos de prueba el modelo reconoce el {recall:.0%} de los edificios de esta clase. "
                   f"Variables más influyentes: {lista_importancia(META['importancias_clf'])}.")
        if recall < 0.6:
            st.warning(f"{NOMBRES_ESTRUCTURA[pred]} es una clase poco frecuente y el modelo la reconoce con baja "
                       "fiabilidad. Considerá también la segunda opción.")
        elif proba[k] < 0.5:
            st.info("Ninguna estructura supera el 50%: el caso es ambiguo para el modelo.")
        if st.button("Guardar en el registro", key="log_c", type="tertiary"):
            registrar("estructura", registro, pred)
            st.caption("Guardado.")

# ------------------------------------------------------------------ CARGA MASIVA
with tab_lote:
    st.write("Estimá el precio de varios inmuebles a la vez subiendo un CSV con una fila por inmueble. Las columnas "
             "que falten se completan con valores típicos.")
    st.download_button("Descargar plantilla", pd.DataFrame([registro]).to_csv(index=False).encode("utf-8"),
                       "plantilla_tokyo.csv", "text/csv")
    archivo = st.file_uploader("Archivo CSV", type="csv", label_visibility="collapsed")
    if archivo is not None:
        try:
            lote = pd.read_csv(archivo)
            if "ward" not in lote.columns or "area_terreno_m2" not in lote.columns:
                st.error("El CSV debe tener al menos las columnas ward y area_terreno_m2.")
            elif len(lote) > 5000:
                st.error("Máximo 5.000 filas por archivo.")
            else:
                desconocidos = set(lote["ward"].astype(str)) - set(opciones("ward"))
                if desconocidos:
                    st.warning(f"Wards no reconocidos: {', '.join(sorted(desconocidos)[:5])}")
                for c in set(REG["columnas"]) - set(lote.columns):
                    lote[c] = np.nan
                out = lote.copy()
                out["precio_estimado_yen"] = np.expm1(predecir_precio(lote)).round(-3)
                st.write(f"{len(out)} estimaciones.")
                st.dataframe(out.head(50), use_container_width=True)
                st.download_button("Descargar resultados", out.to_csv(index=False).encode("utf-8"),
                                   "estimaciones_tokyo.csv", "text/csv")
        except Exception as e:   # noqa: BLE001 — se informa sin romper la app
            st.error(f"No se pudo procesar el archivo: {e}")

# ------------------------------------------------------------------ ACERCA DE
with tab_info:
    mr, mc = REG["metricas_test"], CLF["metricas_test"]
    st.markdown(
        f"**Precio.** {REG['modelo']} sobre el logaritmo del precio, comparado con Regresión Lineal y Random Forest. "
        f"R² en escala log {mr['R2_log']:.3f}; error porcentual mediano {mr['MdAPE']:.1f}%; el "
        f"{mr['pct_dentro_x2']:.0f}% de las estimaciones queda dentro de un factor 2 del precio real.\n\n"
        f"**Estructura.** {CLF['modelo']}, comparado con Regresión Logística, Árbol de Decisión, Naive Bayes y "
        f"Random Forest. F1 macro {mc['F1_macro']:.3f}.")
    st.dataframe(pd.DataFrame({"Precisión": mc["precision"], "Recall": mc["recall"], "F1": mc["f1"]})
                 .rename(index=NOMBRES_ESTRUCTURA).round(2), use_container_width=True)
    st.markdown(
        "**Limitaciones**\n\n"
        "- Es una estimación orientativa basada en precios históricos autoreportados; no reemplaza una tasación.\n"
        "- No considera estado de conservación, calidad constructiva, piso, vista ni condiciones de la operación.\n"
        "- Es menos confiable en el segmento de mayor valor, en islas y municipios con pocas operaciones, y fuera "
        "de los rangos observados.\n"
        "- Debe reentrenarse periódicamente: los precios cambian con el tiempo.\n"
        "- Las estructuras poco frecuentes (SRC, Otros) se reconocen con menor fiabilidad.")
