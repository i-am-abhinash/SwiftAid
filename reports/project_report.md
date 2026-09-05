# Project Report: Intelligent Ambulance Arrival-Time Prediction & Dispatch Assistance System

## 1. Problem Statement & Objective
Emergency dispatchers must quickly identify and assign the most suitable ambulance to a patient in critical condition. Often, dispatchers rely on heuristics or simple proximity, which may not account for real-time traffic, weather, or road types.

**Objective:** Build a decision-support system that helps dispatchers choose the most suitable available ambulance by predicting the estimated time of arrival (ETA) using a machine-learning regression model. The system recommends the fastest option, but the human dispatcher makes the final call.

## 2. ML Approach
This is a **Supervised Regression** problem, not classification, because the target variable (`actual_time`) is a continuous value measured in minutes. 

We used a **Gradient Boosting Regressor** as our final model because it natively handles the non-linear multiplicative effects of traffic and weather delays better than standard Linear Regression.

## 3. Dataset Generation & Validation Findings
**Important Note:** The model is trained on a **synthetic dataset**. 

During initial data exploration, several real-world datasets were evaluated and ultimately rejected for the core training task:
1. `emergency_service_routing_with_timestamps.csv`: Although it contained relevant columns, data validation revealed a correlation of ~0.00 between `Response_Time` and every input feature (distance, traffic, weather). The target was generated independently of the features, making it impossible for an ML model to learn any real signal.
2. Other datasets (e.g., GPS pings, 911 calls) lacked a continuous response-time target or required complex trip-reconstruction beyond the scope of this prototype.

Because of this, we generated `/data/ambulance_synthetic.csv` (10,000 rows) using a deterministic formula with added Gaussian noise to simulate real-world variance. Features include `distance_km`, `traffic_level`, `hour`, `day_type`, `weather`, `road_type`, and `ambulance_speed_kmph`. Our correlation matrix proved that our synthetic target `actual_time` properly correlated with `distance_km` (+0.56) and speed (-0.58), making the ML task valid and learnable.

## 4. Model Comparison
We evaluated three models on an 80/20 train/test split. The metrics below highlight that tree-based models vastly outperformed the linear baseline.

| Model | MAE (mins) | RMSE (mins) | R² |
|---|---|---|---|
| Linear Regression | 21.39 | 29.98 | 0.7619 |
| Random Forest Regressor | 6.01 | 10.93 | 0.9684 |
| **Gradient Boosting Regressor** | **5.98** | **10.02** | **0.9734** |

*The Gradient Boosting Regressor was saved as the final model (`best_model.pkl`).*

## 5. System Architecture
```text
[ E911 / Carrier Location ] --> POST /incoming-call
                                      |
[ Dispatcher Dashboard ]  --> POST /recommend
                                      |
[ FastAPI Backend ] <------> [ Open-Meteo (Weather) ]
        |             <------> [ OSRM / Google Routes (Traffic) ]
        v
[ Gradient Boosting ML Model ]
```
- **Automated Input Collection (Zero-Manual-Entry Design):** Time is critical. The dispatcher never types weather, traffic, hour, day, or road type. The incoming call payload provides coordinates; the backend automatically queries live weather APIs and routing APIs (simulated in this prototype) to build the feature vector in real-time. The system falls back safely to haversine distance if external APIs fail.
- **Frontend:** Provides a map-based incident view (editable only as an override) and displays ranked recommendations.
- **Backend (FastAPI):** Assembles API data, ranks ambulances, and tracks fleet status via SQLite.
- **Database:** Stores current fleet status and logs completed trips.

## 6. Limitations & Considerations
While highly functional, this prototype has several constraints:
- **Synthetic Data:** The model learns from simulated patterns, not real historical local data. It must be retrained on genuine local dispatch logs before real-world use.
- **Prediction Not Guaranteed:** Traffic conditions can change abruptly *after* an ambulance is dispatched.
- **Unusual Events:** The model does not account for major road closures, accidents, or extreme anomalies.
- **Safety First:** This is a **decision-support tool**. It assists but *does not replace* the human dispatcher.

## 7. Privacy Notes
No real patient data is used or stored in this system. All incidents are processed using anonymous coordinates, and internal tracking utilizes generic IDs (e.g., `AMB-001`, `TRP-101`) to comply with healthcare data privacy standards.
