"""
Фінальний навчальний прототип AI-компонента прогнозування ETA.
Запуск: python src/eta_ai_prototype.py
Залежності: numpy, pandas, scikit-learn.
Усі дані синтетичні; прямого підключення до GPS/API немає.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "eta_test_dataset.csv"
FEATURES = ["distance_km", "speed_kmh", "traffic_factor", "stops_remaining"]

def train_model(data_path=DATA_PATH):
    data = pd.read_csv(data_path)
    X, y = data[FEATURES], data["eta_minutes"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7
    )
    model = RandomForestRegressor(
        n_estimators=160, max_depth=8, random_state=7
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "MAE_minutes": float(mean_absolute_error(y_test, pred)),
        "RMSE_minutes": float(mean_squared_error(y_test, pred) ** 0.5),
        "R2": float(r2_score(y_test, pred)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    return model, data, metrics

def validate_input(distance_km, speed_kmh, traffic_factor, stops_remaining):
    values = [distance_km, speed_kmh, traffic_factor, stops_remaining]
    if any(v is None for v in values):
        return False, "Не всі вхідні ознаки передані"
    try:
        d, s, t, stops = map(float, values)
    except (TypeError, ValueError):
        return False, "Вхідні ознаки мають некоректний тип"
    if not all(np.isfinite(v) for v in [d, s, t, stops]):
        return False, "Виявлено нескінченне або невизначене значення"
    if d < 0 or s <= 0 or t < 1.0 or t > 1.5 or stops < 0 or not stops.is_integer():
        return False, "Значення виходять за допустимі фізичні/навчальні межі"
    # Межі навчального набору: distance 0.5..12 km, speed 10..50 km/h, stops 0..8.
    if not (0.5 <= d <= 12 and 10 <= s <= 50 and 0 <= stops <= 8):
        return False, "Ознаки поза діапазоном навчальних даних"
    return True, "OK"

def predict_eta(model, distance_km, speed_kmh, traffic_factor, stops_remaining,
               gps_fresh=True, schedule_eta=None):
    valid, reason = validate_input(distance_km, speed_kmh, traffic_factor, stops_remaining)
    if not gps_fresh:
        return {
            "status": "fallback",
            "eta_minutes": schedule_eta,
            "message": "GPS-дані застарілі: використано розклад/останній валідний прогноз",
            "reason": "stale_gps"
        }
    if not valid:
        return {
            "status": "fallback",
            "eta_minutes": schedule_eta,
            "message": "AI-прогноз не сформовано; потрібна перевірка диспетчера",
            "reason": reason
        }
    row = pd.DataFrame([{
        "distance_km": float(distance_km),
        "speed_kmh": float(speed_kmh),
        "traffic_factor": float(traffic_factor),
        "stops_remaining": int(stops_remaining)
    }], columns=FEATURES)
    value = float(model.predict(row)[0])
    return {
        "status": "predicted",
        "eta_minutes": round(value, 2),
        "message": "Прогноз ETA сформовано; перед публікацією перевіряються актуальність і аномалії",
        "reason": "valid_input"
    }

def main():
    model, data, metrics = train_model()
    print("Метрики контрольної вибірки:")
    for key, value in metrics.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")
    result = predict_eta(model, 5.0, 30.0, 1.2, 3, gps_fresh=True, schedule_eta=14.0)
    print("\\nДемонстраційний прогноз:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    stale = predict_eta(model, 5.0, 30.0, 1.2, 3, gps_fresh=False, schedule_eta=14.0)
    print("\\nРезервний режим:")
    print(json.dumps(stale, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
