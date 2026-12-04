# Riesgo de default en tarjetas de crédito
Estima la probabilidad de que un cliente no pague el próximo resumen de su tarjeta a partir de su historial de pagos de los últimos 6 meses.

## Cómo está hecha

1. El modelo (pipeline de scikit-learn: `preprocess` + imputación/escalado/one-hot + `XGBClassifier`)
   se entrena en Colab (notebook de modelado).
2. Se empaqueta con **MLflow** (`mlflow.sklearn.save_model`, cloudpickle, `predict_proba`) en `model/`.
3. La app (`app.py`, con **Streamlit**) carga el paquete con `mlflow.pyfunc.load_model` y expone:
   - un formulario para predecir un caso,
   - la carga de un CSV para predecir un lote.
4. Cada predicción se registra en `logs/bitacora.csv` (descargable desde la barra lateral).

## Versión del modelo

| Campo | Valor |
|---|---|
| Versión | 1.0.0 |
| Fecha de entrenamiento | 2026-12-04 |
| Regla de alerta | score ≥ 0.327 (≈ 20% de mayor riesgo) |
| Recall@20% (evaluación) | 0.524 |
| Average precision (evaluación) | 0.567 |
| ROC AUC (evaluación) | 0.79 |
| Python | 3.13.16 |

## Ejecutarla en una computadora

```bash
pip install -r requirements.txt
streamlit run app.py
```

Usar Python 3.13.16 (la misma versión con la que se guardó el modelo).

## Publicarla

Repositorio en GitHub → [share.streamlit.io](https://share.streamlit.io) → *Create app* →
archivo principal `app/app.py` → en *Advanced settings* elegir Python 3.13.
