"""App riesgo de default de tarjetas de crédito, modelo XGBoost empaquetado con MLflow."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import streamlit as st

# Rutas relativas a la carpeta de app.py
CARPETA = Path(__file__).parent
RUTA_BITACORA = CARPETA / "logs" / "bitacora.csv"
TARGET = "default_pay_next_month"

st.set_page_config(page_title="Riesgo de default · Tarjetas de crédito", page_icon="💳")

# 1. etiquetas
# Códigos del dataset original -> textos para el formulario (el modelo recibe los códigos)
EDUCACION = {"Posgrado": 1, "Universidad": 2, "Secundario": 3, "Otros": 4}
ESTADO_CIVIL = {"Casado/a": 1, "Soltero/a": 2, "Otro": 3}
ESTADO_PAGO = {
    "Sin consumo": -2,
    "Pagó el total": -1,
    "Pagó el mínimo": 0,
    **{f"{m} mes{'es' if m > 1 else ''} de atraso": m for m in range(1, 9)},
}
MESES = ["Septiembre", "Agosto", "Julio", "Junio", "Mayo", "Abril"]   # sufijos 1 a 6

# Campos que se guardan en la bitácora como "resumen de la entrada"
CAMPOS_RESUMEN = ["limit_bal", "age", "education", "marriage", "pay_1", "pay_2", "bill_amt1", "pay_amt1"]


#2. carga
@st.cache_resource          # el modelo se carga una sola vez, no en cada interacción
def cargar_modelo():
    return mlflow.pyfunc.load_model(str(CARPETA / "model"))


@st.cache_data
def cargar_config():
    with open(CARPETA / "app_config.json", encoding="utf-8") as f:
        return json.load(f)


modelo = cargar_modelo()
cfg = cargar_config()
COLUMNAS = cfg["columnas"]



# 3. predicción y bitácora
def preparar_entrada(df: pd.DataFrame) -> pd.DataFrame:
    # Mismo orden y mismos tipos que en el entrenamiento (la firma de MLflow los valida)
    return df[COLUMNAS].astype(cfg["tipos"])


def puntuar(entrada: pd.DataFrame):
    # Devuelve el score de default de cada fila y el tiempo total en milisegundos
    inicio = time.perf_counter()
    score = np.asarray(modelo.predict(entrada))[:, 1]   # columna 1 = P(default)
    return score, (time.perf_counter() - inicio) * 1000


def alerta_top(score, cupo):
    # Misma regla que en el modelado: alerta al cupo% de mayor score del lote
    k = int(np.ceil(len(score) * cupo))
    alerta = np.zeros(len(score), dtype=int)
    alerta[np.argsort(-score, kind="stable")[:k]] = 1
    return alerta


def registrar_bitacora(entrada, score, alerta, origen, tiempo_ms):
    # Una fila por predicción: fecha y hora, versión, resumen de la entrada, predicción y tiempo
    RUTA_BITACORA.parent.mkdir(exist_ok=True)
    filas = pd.DataFrame({
        "fecha_hora_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version_modelo": cfg["version_modelo"],
        "origen": origen,
        "id": entrada["id"].values,
        "resumen_entrada": [json.dumps(r, default=str) for r in entrada[CAMPOS_RESUMEN].to_dict("records")],
        "score_default": np.round(score, 6),
        "alerta": alerta,
        "tiempo_ms": round(tiempo_ms / len(entrada), 3),   # tiempo prorrateado por predicción
        "tiempo_total_ms": round(tiempo_ms, 2),             # tiempo de la llamada completa
    })
    filas.to_csv(RUTA_BITACORA, mode="a", header=not RUTA_BITACORA.exists(), index=False)


#4. barra lateral
with st.sidebar:
    st.header("Ficha del modelo")
    st.write(f"**Versión:** {cfg['version_modelo']}")
    st.write(f"**Entrenado:** {cfg['fecha_entrenamiento']}")
    st.write(f"**Algoritmo:** {cfg['algoritmo']}")
    st.write(f"**Regla de alerta:** score ≥ {cfg['umbral_alerta']:.3f} "
             f"(equivale al {cfg['cupo']:.0%} de mayor riesgo en evaluación)")
    st.write("**Métricas en el conjunto de evaluación:**")
    st.json(cfg["metricas_evaluacion"])
    if RUTA_BITACORA.exists():
        st.download_button("Descargar bitácora", RUTA_BITACORA.read_bytes(),
                           file_name="bitacora.csv", mime="text/csv")
    st.caption("Datos: Default of Credit Card Clients (UCI). Uso exclusivamente académico. "
               "El score prioriza gestiones preventivas: no es un rechazo automático.")

st.title("💳 Riesgo de default en tarjetas de crédito")
st.write("Estima la probabilidad de que un cliente no pague el próximo resumen, "
         "a partir de su historial de los últimos 6 meses.")

tab_caso, tab_lote = st.tabs(["Un caso", "Lote (CSV)"])

# 5. un caso
with tab_caso:
    num = cfg["numericas"]
    with st.form("formulario"):
        c1, c2 = st.columns(2)
        limit_bal = c1.number_input("Límite de crédito (NTD)", min_value=0.0,
                                    value=num["limit_bal"]["default"], step=10000.0)
        age = c2.number_input("Edad", min_value=18, max_value=100, value=int(num["age"]["default"]))
        education = c1.selectbox("Nivel educativo", list(EDUCACION), index=1)
        marriage = c2.selectbox("Estado civil", list(ESTADO_CIVIL), index=1)

        st.subheader("Historial de los últimos 6 meses")
        caso = {"id": 0, "limit_bal": limit_bal, "sex": cfg["sex_default"],   # sex no se usa para predecir
                "education": EDUCACION[education], "marriage": ESTADO_CIVIL[marriage], "age": age}
        for i, mes in enumerate(MESES, start=1):
            a, b, c = st.columns(3)
            caso[f"pay_{i}"] = ESTADO_PAGO[a.selectbox(f"Estado de pago · {mes}", list(ESTADO_PAGO), index=2)]
            caso[f"bill_amt{i}"] = b.number_input(f"Resumen · {mes}", value=num[f"bill_amt{i}"]["default"],
                                                  step=1000.0)
            caso[f"pay_amt{i}"] = c.number_input(f"Pagado · {mes}", min_value=0.0,
                                                 value=num[f"pay_amt{i}"]["default"], step=500.0)
        enviado = st.form_submit_button("Predecir", type="primary", key="predecir")

    if enviado:
        entrada = preparar_entrada(pd.DataFrame([caso]))
        score, tiempo_ms = puntuar(entrada)
        alerta = (score >= cfg["umbral_alerta"]).astype(int)
        registrar_bitacora(entrada, score, alerta, "caso", tiempo_ms)

        st.metric("Score de default", f"{score[0]:.1%}")
        if alerta[0]:
            st.error(f"ALERTA: el cliente está dentro del {cfg['cupo']:.0%} de mayor riesgo. "
                     "Se sugiere una gestión preventiva.")
        else:
            st.success("Sin alerta: el riesgo está por debajo del umbral vigente.")
        with st.expander("Ver los datos enviados al modelo"):
            st.dataframe(entrada, hide_index=True)

# 6. lote
with tab_lote:
    st.write("Suban un CSV con las mismas columnas que el dataset original "
             "(acepta los nombres de Kaggle o en minúsculas; si trae la columna objetivo, se ignora).")
    plantilla = pd.DataFrame([{c: (num[c]["default"] if c in num else 0) for c in COLUMNAS}])
    plantilla["sex"], plantilla["education"], plantilla["marriage"] = cfg["sex_default"], 2, 2
    st.download_button("Descargar plantilla CSV", plantilla.to_csv(index=False),
                       file_name="plantilla.csv", mime="text/csv")

    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        lote = pd.read_csv(archivo)
        # Nombres como en el modelado: minúsculas, PAY_0 -> pay_1
        lote.columns = lote.columns.str.lower()
        lote = lote.rename(columns={"pay_0": "pay_1", "default.payment.next.month": TARGET})
        faltantes = [c for c in COLUMNAS if c not in lote.columns]
        if faltantes:
            st.error(f"Faltan columnas en el archivo: {', '.join(faltantes)}")
        else:
            try:
                entrada = preparar_entrada(lote)
                # MLflow valida el lote contra la firma del modelo (columnas y tipos)
                score, tiempo_ms = puntuar(entrada)
            except Exception as error:
                st.error(f"El modelo rechazó los datos: {error}")
            else:
                alerta = (score >= cfg["umbral_alerta"]).astype(int)
                registrar_bitacora(entrada, score, alerta, "lote", tiempo_ms)

                resultado = pd.DataFrame({
                    "id": entrada["id"].values,
                    "score_default": score.round(6),
                    "alerta_umbral": alerta,                          # regla fija (igual que un caso)
                    "alerta_cupo": alerta_top(score, cfg["cupo"]),    # 20% de mayor riesgo de ESTE lote
                    "version_modelo": cfg["version_modelo"],
                })
                resultado["ranking"] = resultado["score_default"].rank(ascending=False, method="first").astype(int)
                resultado = resultado.sort_values("ranking")

                c1, c2, c3 = st.columns(3)
                c1.metric("Clientes", f"{len(resultado):,}")
                c2.metric("Alertas por umbral", f"{resultado['alerta_umbral'].mean():.1%}")
                c3.metric("Tiempo", f"{tiempo_ms:,.0f} ms")
                st.bar_chart(np.histogram(score, bins=20, range=(0, 1))[0])
                st.dataframe(resultado.head(100), hide_index=True)
                st.download_button("Descargar predicciones", resultado.to_csv(index=False),
                                   file_name="predicciones.csv", mime="text/csv")
