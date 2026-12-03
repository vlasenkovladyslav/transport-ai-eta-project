"""
Навчальний прототип прогнозування ETA для міського транспорту.
Потрібні бібліотеки: numpy, pandas, scikit-learn.
Запуск: python eta_ai_prototype.py
Дані синтетичні, призначені для демонстрації.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

rng = np.random.default_rng(42)
n = 100
distance = np.round(rng.uniform(0.5, 12, n), 2)
speed = np.round(rng.uniform(10, 50, n), 1)
traffic = rng.choice([1.0, 1.2, 1.5], size=n, p=[0.4, 0.35, 0.25])
stops = rng.integers(0, 9, size=n)
noise = rng.normal(0, 0.35, n)
eta = np.maximum(1, distance / speed * 60 * traffic + stops * 0.35 + 0.5 + noise)

data = pd.DataFrame({
    "distance_km": distance,
    "speed_kmh": speed,
    "traffic_factor": traffic,
    "stops_remaining": stops,
    "eta_minutes": np.round(eta, 2)
})
features = ["distance_km", "speed_kmh", "traffic_factor", "stops_remaining"]
X, y = data[features], data["eta_minutes"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)
model = RandomForestRegressor(n_estimators=160, max_depth=8, random_state=7)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Оцінювання моделі:")
print(f"MAE: {mean_absolute_error(y_test, pred):.2f} хв")
print(f"RMSE: {mean_squared_error(y_test, pred) ** 0.5:.2f} хв")
print(f"R²: {r2_score(y_test, pred):.3f}")

print("\\nТестування на п'яти прикладах:")
for i, idx in enumerate(X_test.index[:5], 1):
    expected = float(y.loc[idx])
    received = float(model.predict(X.loc[[idx]])[0])
    ok = abs(expected - received) <= 2.0
    print(f"{i}. Очікувано: {expected:.1f} хв; отримано: {received:.1f} хв; "
          f"похибка: {abs(expected-received):.1f} хв; коректно: {'так' if ok else 'ні'}")

def predict_eta(distance_km, speed_kmh, traffic_factor, stops_remaining):
    values = [distance_km, speed_kmh, traffic_factor, stops_remaining]
    if any(v is None for v in values):
        return {"status": "fallback", "message": "Неповні дані: використати розклад"}
    if distance_km < 0 or speed_kmh <= 0 or traffic_factor < 1 or stops_remaining < 0:
        return {"status": "fallback", "message": "Некоректні дані: прогноз не формується"}
    sample = pd.DataFrame([dict(zip(features, values))])
    return {"status": "ok", "eta_minutes": round(float(model.predict(sample)[0]), 1)}

print("\\nПриклад запиту:", predict_eta(3.2, 28, 1.2, 2))
