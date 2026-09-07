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
[ Caller Phone (Twilio Voice) ] --> POST /twilio/voice
                                      |
[ Twilio SMS ] <----------------------| (Sends Location Link)
                                      |
[ Caller Browser GPS ] -----------> POST /incidents/.../location
                                      |
[ Dispatcher Dashboard ]  --------> GET /incidents/active
                                      |
[ FastAPI Backend ] <------> [ Open-Meteo (Weather) ]
        |             <------> [ OSRM / Google Routes (Traffic) ]
        v
[ Gradient Boosting ML Model ]
```
- **Real Call & Location Capture:** A real phone number is integrated via Twilio. When called, it greets the user and sends an SMS link. The link requests precise GPS location via the browser's Geolocation API. This captures real user coordinates rather than simulated payloads.
- **Automated Input Collection (Zero-Manual-Entry Design):** Time is critical. The dispatcher never types coordinates, weather, traffic, hour, day, or road type. Once the location is received from the caller's phone, the backend automatically queries live weather and routing APIs to build the feature vector in real-time.
- **Frontend:** Provides a live incident queue that polls for active calls and auto-triggers ambulance recommendations the moment GPS data arrives.
- **Backend (FastAPI):** Assembles API data, ranks ambulances, interfaces with Twilio webhooks, and tracks fleet status via SQLite.
- **Database:** Stores incidents, current fleet status, and logs completed trips.

## 6. Limitations & Considerations
While highly functional, this prototype has several constraints:
- **SMS Location limitation:** This flow depends on the caller having a smartphone with SMS, a working browser, and granting location permissions. This takes extra interaction and time, and is meaningfully slower and less reliable than true E911 carrier location (which is instant and requires no caller action).
- **Synthetic Data:** The model learns from simulated patterns, not real historical local data. It must be retrained on genuine local dispatch logs before real-world use.
- **Safety First:** This is a **decision-support tool**. It assists but *does not replace* the human dispatcher.

## 7. Privacy & Safety Notes
- **Personal Data:** Real phone numbers and real GPS coordinates are personal data. For any demo, test/personal numbers are used, and caller IDs are masked in the UI. Never publish real caller data.
- **No Real EMS Connection:** This system operates on an independent Twilio number and is not tied to the actual 911 emergency network. Internal tracking utilizes generic IDs (e.g., `AMB-001`, `TRP-101`) to comply with healthcare data privacy standards.
