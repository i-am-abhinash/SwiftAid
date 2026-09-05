from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import os
import pandas as pd
import math
from typing import Literal, List

from api.database import init_db, get_db_connection

# Initialize database on startup
init_db()

app = FastAPI(title="Ambulance Arrival-Time Prediction API")

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, 'models', 'best_model.pkl')

try:
    best_model = joblib.load(model_path)
    print(f"Model successfully loaded from {model_path}")
except Exception as e:
    best_model = None
    print(f"Warning: Error loading model: {e}")

class PredictionRequest(BaseModel):
    distance_km: float = Field(..., gt=0)
    traffic_level: Literal['Low', 'Medium', 'Heavy']
    hour: int = Field(..., ge=0, le=23)
    day_type: Literal['Weekday', 'Weekend']
    weather: Literal['Clear', 'Rain', 'Storm']
    road_type: Literal['Highway', 'Local Road', 'Unpaved Road']
    ambulance_speed_kmph: float = Field(..., gt=0)

class PredictionResponse(BaseModel):
    predicted_time_minutes: float

class Ambulance(BaseModel):
    ambulance_id: str
    latitude: float
    longitude: float
    status: str

class IncomingCall(BaseModel):
    call_id: str
    latitude: float
    longitude: float

class RecommendRequest(BaseModel):
    call_id: str

class RecommendationResponse(BaseModel):
    ambulance_id: str
    distance_km: float
    predicted_time_minutes: float
    is_recommended: bool
    fallback_used: bool
    traffic_level: str
    weather: str

def haversine_distance(lat1, lon1, lat2, lon2):
    import math
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a)) 
    r = 6371
    return c * r

import urllib.request
import json
from datetime import datetime

active_incidents = {}
weather_cache = {}

def get_weather(lat, lon):
    cache_key = f"{round(lat, 2)},{round(lon, 2)}"
    now = datetime.now()
    if cache_key in weather_cache:
        cached_data, timestamp = weather_cache[cache_key]
        if (now - timestamp).total_seconds() < 600:
            return cached_data
    try:
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=3.0) as response:
            data = json.loads(response.read().decode())
            code = data['current_weather']['weathercode']
            if code <= 3: weather = 'Clear'
            elif code < 71: weather = 'Rain'
            else: weather = 'Storm'
            weather_cache[cache_key] = (weather, now)
            return weather
    except Exception as e:
        print(f"Weather API fallback triggered: {e}")
        return None

def get_routing(origin_lat, origin_lon, dest_lat, dest_lon):
    # Simulated Google Routes API call
    # In production, this would make an HTTP request to Google Maps Routes API
    try:
        dist = haversine_distance(origin_lat, origin_lon, dest_lat, dest_lon)
        route_dist = dist * 1.3
        hour = datetime.now().hour
        if hour in [8, 9, 17, 18]: traffic_ratio = 1.6
        elif hour in [7, 10, 16, 19]: traffic_ratio = 1.3
        else: traffic_ratio = 1.0
        return {"distance_km": route_dist, "traffic_ratio": traffic_ratio}
    except Exception:
        return None

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": best_model is not None}

@app.post("/incoming-call")
def incoming_call(call: IncomingCall):
    active_incidents[call.call_id] = {
        "latitude": call.latitude,
        "longitude": call.longitude,
        "timestamp": datetime.now()
    }
    return {"message": "Incident created", "call_id": call.call_id}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if best_model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
        
    input_data = pd.DataFrame([{
        'distance_km': request.distance_km,
        'traffic_level': request.traffic_level,
        'hour': request.hour,
        'day_type': request.day_type,
        'weather': request.weather,
        'road_type': request.road_type,
        'ambulance_speed_kmph': request.ambulance_speed_kmph
    }])
    
    try:
        prediction = best_model.predict(input_data)[0]
        prediction = max(1.0, float(prediction))
        return {"predicted_time_minutes": round(prediction, 2)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/ambulances/available", response_model=List[Ambulance])
def get_available_ambulances():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT ambulance_id, latitude, longitude, status FROM ambulances WHERE status = 'Available'")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

@app.post("/recommend", response_model=List[RecommendationResponse])
def recommend_ambulance(request: RecommendRequest):
    if best_model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
        
    incident = active_incidents.get(request.call_id)
    if not incident:
        raise HTTPException(status_code=404, detail="Incident not found. Send POST /incoming-call first.")
        
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT ambulance_id, latitude, longitude FROM ambulances WHERE status = 'Available'")
    available_ambulances = cursor.fetchall()
    conn.close()
    
    if not available_ambulances:
        raise HTTPException(status_code=404, detail="No available ambulances.")
        
    # Auto-fetch Weather
    weather = get_weather(incident['latitude'], incident['longitude'])
    used_weather_fallback = False
    if not weather:
        weather = 'Clear'
        used_weather_fallback = True
        
    # Auto-fetch Time
    now = datetime.now()
    hour = now.hour
    day_type = 'Weekend' if now.weekday() >= 5 else 'Weekday'
    
    recommendations = []
    
    for amb in available_ambulances:
        used_routing_fallback = False
        routing = get_routing(amb['latitude'], amb['longitude'], incident['latitude'], incident['longitude'])
        
        if routing:
            dist_km = routing['distance_km']
            ratio = routing['traffic_ratio']
            if ratio > 1.5: traffic_level = 'Heavy'
            elif ratio > 1.1: traffic_level = 'Medium'
            else: traffic_level = 'Low'
        else:
            used_routing_fallback = True
            dist_km = haversine_distance(amb['latitude'], amb['longitude'], incident['latitude'], incident['longitude'])
            traffic_level = 'Medium'
            
        # Model requires exactly these categories, we satisfy them without retraining
        road_type = 'Local Road' # Internal default per instructions
        avg_speed = 50.0 
        
        input_df = pd.DataFrame([{
            'distance_km': dist_km,
            'traffic_level': traffic_level,
            'hour': hour,
            'day_type': day_type,
            'weather': weather,
            'road_type': road_type,
            'ambulance_speed_kmph': avg_speed
        }])
        
        try:
            pred_time = best_model.predict(input_df)[0]
            pred_time = max(1.0, float(pred_time))
        except Exception as e:
            pred_time = 999.9
            
        recommendations.append({
            "ambulance_id": amb['ambulance_id'],
            "distance_km": round(dist_km, 2),
            "predicted_time_minutes": round(pred_time, 2),
            "is_recommended": False,
            "fallback_used": used_weather_fallback or used_routing_fallback,
            "traffic_level": traffic_level,
            "weather": weather
        })
        
    recommendations.sort(key=lambda x: x['predicted_time_minutes'])
    if recommendations:
        recommendations[0]['is_recommended'] = True
        
    return recommendations

@app.post("/dispatch/{ambulance_id}")
def dispatch_ambulance(ambulance_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE ambulances SET status = 'Busy' WHERE ambulance_id = ?", (ambulance_id,))
    conn.commit()
    conn.close()
    return {"message": f"Ambulance {ambulance_id} dispatched and marked as Busy."}

class TripCompletionRequest(BaseModel):
    ambulance_id: str
    predicted_time: float
    actual_time: float
    patient_latitude: float
    patient_longitude: float

@app.post("/trips/{trip_id}/complete")
def complete_trip(trip_id: str, request: TripCompletionRequest):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
    INSERT INTO trips (trip_id, ambulance_id, predicted_time, actual_time, patient_latitude, patient_longitude)
    VALUES (?, ?, ?, ?, ?, ?)
    ''', (trip_id, request.ambulance_id, request.predicted_time, request.actual_time, request.patient_latitude, request.patient_longitude))
    
    cursor.execute("UPDATE ambulances SET status = 'Available' WHERE ambulance_id = ?", (request.ambulance_id,))
    
    conn.commit()
    conn.close()
    return {"message": f"Trip {trip_id} logged. Ambulance {request.ambulance_id} is now Available."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
