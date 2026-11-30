"""
entrenar_modelos.py
===================================================================
Regenera, de forma reproducible, los artefactos que consume la app del TP4 a
partir del dataset limpio del TP1 (`data/tokyo_tp1_procesado.parquet` o `.csv`).

Replica EXACTAMENTE el preprocesamiento y los hiperparámetros finales elegidos en
los notebooks:
  - TP2: XGBoost sobre log1p(precio)            -> tp2_mejor_regresor.joblib
  - TP3: XGBoost con pesos de clase balanceados -> tp3_mejor_clasificador.joblib
y calcula los metadatos que la app necesita para construir el formulario,
validar entradas y dar contexto (rangos, opciones, medianas por zona, desvío de
residuos, recall por clase, distribución histórica e importancia de variables).

Uso:
    python entrenar_modelos.py                       # usa data/tokyo_tp1_procesado.parquet
    python entrenar_modelos.py --datos ruta/al/archivo.csv

Salidas (outputs/models/):
    tp2_mejor_regresor.joblib, tp3_mejor_clasificador.joblib, app_metadata.joblib
===================================================================
"""
import argparse
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, mean_squared_error, precision_recall_fscore_support, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
OUT_DIR = "outputs/models"


def _detectar_device():
    """XGBoost en GPU (CUDA) si existe; los modelos se guardan igual en modo CPU."""
    try:
        XGBRegressor(n_estimators=1, device="cuda").fit(np.zeros((4, 2)), [0, 1, 0, 1])
        return "cuda"
    except Exception:
        return "cpu"


DEVICE = _detectar_device()

# ----------------------------------------------------------------------------
# Hiperparámetros finales: TP2 conserva la configuración manual (el ajuste no mejoró);
# TP3 usa la configuración hallada por RandomizedSearchCV (mejoró F1 macro 0,591 -> 0,616).
# ----------------------------------------------------------------------------
XGB_REG_PARAMS = dict(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=5)
XGB_CLF_PARAMS = dict(n_estimators=500, learning_rate=0.08, max_depth=9, subsample=0.8,
                      colsample_bytree=0.5, min_child_weight=3)   # ajustados en TP3 §9.2

# ----------------------------------------------------------------------------
# Contrato de columnas (idéntico a los notebooks)
# ----------------------------------------------------------------------------
TARGET_REG = "Total transaction value"
TARGET_CLF = "estructura_principal"
CLASES = ["W", "S", "RC", "SRC", "Otros"]
EXCL_REG = ["precio_m2", "precio_suelo_m2", "Building : Structure", "estructura_principal",
            "District", "Nearest station : Name", "district_agrupado", "estacion_agrupada", TARGET_REG]
EXCL_CLF = [TARGET_CLF, "Building : Structure", "precio_suelo_m2", "District", "Nearest station : Name",
            "district_agrupado", "estacion_agrupada", "Type", "sin_edificio"]
CAT_REG = ["ward", "Type", "zona", "City planning", "Land : Shape",
           "Frontage road : Direction", "Frontage road : Type"]
CAT_CLF = [c for c in CAT_REG if c != "Type"]
LOG_REG = ["area_terreno_m2", "area_construida_m2", "frente_m", "ratio_construido",
           "distancia_estacion_min", "frente_calle_ancho_m"]
LOG_CLF = LOG_REG + ["Total transaction value", "precio_m2"]


def preprocesador(cols_log, cols_num, cols_cat):
    return ColumnTransformer([
        ("num_log", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                              ("esc", StandardScaler())]), cols_log),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("esc", StandardScaler())]), cols_num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cols_cat),
    ])


def importancia_permutacion(pipe, X, y, scoring, n=6000):
    idx = np.random.RandomState(1).choice(len(X), min(n, len(X)), replace=False)
    pi = permutation_importance(pipe, X.iloc[idx], y[idx], scoring=scoring, n_repeats=3,
                                random_state=RANDOM_STATE, n_jobs=1)
    return pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).head(12).to_dict()


# ----------------------------------------------------------------------------
def entrenar_regresion(df):
    print("\n=== TP2 · Regresión del precio (XGBoost) ===")
    X = df.drop(columns=EXCL_REG)
    y = np.log1p(df[TARGET_REG].values.astype(float))
    num = [c for c in X.columns if c not in CAT_REG + LOG_REG]
    pipe = Pipeline([("prep", preprocesador(LOG_REG, num, CAT_REG)),
                     ("model", XGBRegressor(**XGB_REG_PARAMS, tree_method="hist",
                                            random_state=RANDOM_STATE, n_jobs=-1, device=DEVICE))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    t0 = time.time()
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    res = yte - pred
    real, est = np.expm1(yte), np.expm1(pred)
    metricas = {"R2_log": r2_score(yte, pred), "RMSE_log": float(np.sqrt(mean_squared_error(yte, pred))),
                "R2_yen": r2_score(real, est),
                "MdAPE": float(np.median(np.abs(est - real) / real) * 100),
                "MAPE": float(np.mean(np.abs(est - real) / real) * 100),
                "pct_dentro_x2": float((np.abs(res) <= np.log(2)).mean() * 100)}
    print("  Test:", {k: round(v, 3) for k, v in metricas.items()}, f"({time.time()-t0:.0f}s)")
    imp = importancia_permutacion(pipe, Xte, yte, "r2")

    final = clone(pipe).fit(X, y)
    final.named_steps["model"].set_params(device="cpu")
    art = {"pipeline": final, "modelo": "XGBoost", "target_transform": "log1p",
           "columnas": list(X.columns), "residuo_std_log": float(res.std()), "metricas_test": metricas}
    joblib.dump(art, f"{OUT_DIR}/tp2_mejor_regresor.joblib", compress=3)
    return art, imp


def entrenar_clasificacion(df):
    print("\n=== TP3 · Clasificación de la estructura (XGBoost balanceado) ===")
    d = df[df[TARGET_CLF].notna()].reset_index(drop=True)
    X = d.drop(columns=EXCL_CLF)
    y_txt = d[TARGET_CLF].to_numpy(dtype=object)
    y = np.array([CLASES.index(v) for v in y_txt])
    num = [c for c in X.columns if c not in CAT_CLF + LOG_CLF]
    pipe = Pipeline([("prep", preprocesador(LOG_CLF, num, CAT_CLF)),
                     ("model", XGBClassifier(**XGB_CLF_PARAMS, objective="multi:softprob",
                                             eval_metric="mlogloss", tree_method="hist",
                                             random_state=RANDOM_STATE, n_jobs=-1, device=DEVICE))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    t0 = time.time()
    pipe.fit(Xtr, ytr, model__sample_weight=compute_sample_weight("balanced", ytr))
    pred = pipe.predict(Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=range(5), zero_division=0)
    metricas = {"F1_macro": f1_score(yte, pred, average="macro"),
                "precision": dict(zip(CLASES, map(float, p))), "recall": dict(zip(CLASES, map(float, r))),
                "f1": dict(zip(CLASES, map(float, f)))}
    print(f"  Test F1 macro={metricas['F1_macro']:.3f} | recall:",
          {k: round(v, 2) for k, v in metricas["recall"].items()}, f"({time.time()-t0:.0f}s)")
    imp = importancia_permutacion(pipe, Xte, yte, "f1_macro")

    final = clone(pipe).fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
    final.named_steps["model"].set_params(device="cpu")
    art = {"pipeline": final, "modelo": "XGBoost (pesos balanceados)", "clases": CLASES, "usa_int": True,
           "columnas": list(X.columns), "metricas_test": metricas,
           "distribucion": pd.Series(y_txt).value_counts(normalize=True).reindex(CLASES).to_dict()}
    joblib.dump(art, f"{OUT_DIR}/tp3_mejor_clasificador.joblib", compress=3)
    return art, imp


def construir_metadatos(df, imp_reg, imp_clf):
    print("\n=== Metadatos para la app ===")
    meta = {"n_operaciones": len(df), "periodo": (int(df["anio_operacion"].min()), int(df["anio_operacion"].max()))}
    cats = {}
    for c in CAT_REG:
        vc = df[c].dropna().astype(str).value_counts()
        cats[c] = {"valores": sorted(vc.index.tolist()), "moda": vc.index[0]}
    meta["categoricas"] = cats

    nums = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) and c not in ("precio_suelo_m2",):
            s = df[c].dropna()
            if len(s):
                nums[c] = {k: float(v) for k, v in {"min": s.min(), "max": s.max(), "mediana": s.median(),
                                                     "p01": s.quantile(.01), "p99": s.quantile(.99)}.items()}
    meta["numericas"] = nums

    # Geografía: districts por ward (top-100 + Otros) y frecuencias para el frequency encoding.
    meta["district_por_ward"] = (df.groupby("ward")["district_agrupado"]
                                 .apply(lambda s: sorted(set(s) - {"Otros"}) + ["Otros"]).to_dict())
    meta["estaciones_por_ward"] = (df.groupby("ward")["estacion_agrupada"]
                                   .apply(lambda s: [e for e in s.value_counts().index if e != "Otros"] + ["Otros"])
                                   .to_dict())
    meta["district_freq"] = df.groupby("district_agrupado")["district_freq"].first().to_dict()
    meta["estacion_freq"] = df.groupby("estacion_agrupada")["estacion_freq"].first().to_dict()
    meta["zonificacion_por_ward"] = (df.groupby("ward")["City planning"]
                                     .apply(lambda s: s.value_counts().index.tolist()).to_dict())
    # Medianas de edificabilidad por ward + zonificación (para precargar el formulario).
    med = df.groupby(["ward", "City planning"])[["Building coverage ratio", "Floor area ratio"]].median()
    meta["edificabilidad"] = {f"{w}||{cp}": r.to_dict() for (w, cp), r in med.iterrows()}
    meta["zona_por_ward"] = df.groupby("ward")["zona"].agg(lambda s: s.value_counts().index[0]).to_dict()

    # Contexto: distribución histórica del precio (global y por ward).
    precio = df[TARGET_REG]
    meta["log_precio_muestra"] = np.log10(precio.sample(20000, random_state=RANDOM_STATE).values)
    meta["precio_ward"] = df.groupby("ward")[TARGET_REG].apply(
        lambda s: np.log10(s.sample(min(len(s), 3000), random_state=RANDOM_STATE).values)).to_dict()
    meta["precio_m2_ward"] = df.groupby("ward")["precio_m2"].median().to_dict()
    meta["precio_stats"] = {"mediana": float(precio.median()), "p99": float(precio.quantile(.99))}
    meta["importancias_reg"] = imp_reg
    meta["importancias_clf"] = imp_clf
    joblib.dump(meta, f"{OUT_DIR}/app_metadata.joblib", compress=3)
    print("  OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="data/tokyo_tp1_procesado.parquet")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_parquet(args.datos) if args.datos.endswith(".parquet") else pd.read_csv(args.datos)
    print("Dataset:", df.shape)
    _, imp_reg = entrenar_regresion(df)
    _, imp_clf = entrenar_clasificacion(df)
    construir_metadatos(df, imp_reg, imp_clf)
    for f in os.listdir(OUT_DIR):
        print(f"  {f}: {os.path.getsize(os.path.join(OUT_DIR, f))/1e6:.1f} MB")
    print("\nListo. Ahora:  streamlit run app.py")


if __name__ == "__main__":
    main()
