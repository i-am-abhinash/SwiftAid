from fastapi import FastAPI, HTTPException, Request, Form, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
import joblib
import os
import pandas as pd
import math
import urllib.request
import json
from datetime import datetime
from typing import Literal, List

from twilio.twiml.voice_response import VoiceResponse
from twilio.rest import Client

from api.database import init_db, get_db_connection

# Initialize database on startup
init_db()

app = FastAPI(title="Ambulance Arrival-Time Prediction API")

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

weather_cache = {}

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

class Ambulance(BaseModel):
    ambulance_id: str
    latitude: float
    longitude: float
    status: str

class LocationPayload(BaseModel):
    latitude: float
    longitude: float
    accuracy: float

class TripCompletionRequest(BaseModel):
    ambulance_id: str
    predicted_time: float
    actual_time: float
    patient_latitude: float
    patient_longitude: float

def haversine_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a)) 
    r = 6371
    return c * r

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

# ==================== TELEPHONY INTEGRATION ====================

TWILIO_ACCOUNT_SID = os.environ.get('TWILIO_ACCOUNT_SID')
TWILIO_AUTH_TOKEN = os.environ.get('TWILIO_AUTH_TOKEN')
TWILIO_PHONE_NUMBER = os.environ.get('TWILIO_PHONE_NUMBER')
NGROK_URL = os.environ.get('NGROK_URL', 'http://localhost:8000')

@app.post("/twilio/voice")
async def twilio_voice(CallSid: str = Form(...), From: str = Form(...)):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
    INSERT INTO incidents (call_sid, caller_number, status, created_at)
    VALUES (?, ?, ?, ?)
    ''', (CallSid, From, 'awaiting_location', datetime.now().isoformat()))
    conn.commit()
    conn.close()
    
    sms_body = f"SwiftAid Emergency: Click here to securely share your GPS location with dispatch: {NGROK_URL}/share-location/{CallSid}"
    if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
        try:
            client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            client.messages.create(body=sms_body, from_=TWILIO_PHONE_NUMBER, to=From)
        except Exception as e:
            print(f"Twilio SMS Error: {e}")
    else:
        print(f"[MOCK SMS] To: {From} | Body: {sms_body}")

    response = VoiceResponse()
    response.say("Thank you for calling Swift Aid Emergency Dispatch. We have sent a text message to your phone. Please click the link to share your exact location. Please stay on the line.", voice='alice')
    return Response(content=str(response), media_type="application/xml")

@app.get("/share-location/{incident_id}", response_class=HTMLResponse)
def share_location_page(incident_id: str):
    html = f"""
    <!DOCTYPE html>
    <html>
    <head><title>SwiftAid Location Sharing</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body {{ font-family: Arial; text-align: center; padding: 20px; background: #f4f4f9; }}
        .btn {{ padding: 15px 30px; font-size: 18px; background: #d9534f; color: white; border: none; border-radius: 8px; margin-top: 20px; cursor: pointer; }}
        #status {{ margin-top: 20px; color: #555; font-weight: bold; }}
    </style>
    </head>
    <body>
        <h2>🚨 Emergency Location Services</h2>
        <p>Please share your location to help the ambulance find you faster.</p>
        <button class="btn" onclick="shareLocation()">Share Exact Location</button>
        <div id="status"></div>
        <script>
            function shareLocation() {{
                const status = document.getElementById('status');
                status.innerText = "Locating...";
                if (!navigator.geolocation) {{
                    status.innerText = "Geolocation is not supported by your browser. Please verbally state your location to the dispatcher.";
                    return;
                }}
                navigator.geolocation.getCurrentPosition(async (position) => {{
                    status.innerText = "Sending location...";
                    try {{
                        const res = await fetch('/incidents/{incident_id}/location', {{
                            method: 'POST',
                            headers: {{ 'Content-Type': 'application/json' }},
                            body: JSON.stringify({{
                                latitude: position.coords.latitude,
                                longitude: position.coords.longitude,
                                accuracy: position.coords.accuracy
                            }})
                        }});
                        if(res.ok) {{
                            status.innerText = "Location received! Help is on the way.";
                        }} else {{
                            status.innerText = "Error sending location. Please tell the dispatcher.";
                        }}
                    }} catch (e) {{
                        status.innerText = "Network error. Please tell the dispatcher.";
                    }}
                }}, (error) => {{
                    status.innerText = "Location access denied. Please verbally state your location to the dispatcher.";
                }}, {{ enableHighAccuracy: true, timeout: 10000 }});
            }}
        </script>
    </body>
    </html>
    """
    return html

@app.post("/incidents/{incident_id}/location")
def update_location(incident_id: str, payload: LocationPayload):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
    UPDATE incidents 
    SET latitude = ?, longitude = ?, accuracy = ?, status = 'location_received'
    WHERE call_sid = ?
    ''', (payload.latitude, payload.longitude, payload.accuracy, incident_id))
    conn.commit()
    conn.close()
    return {"message": "Location updated"}

@app.get("/incidents/active")
def get_active_incidents():
    conn = get_db_connection()
    cursor = conn.cursor()
    # Fetch recent active incidents
    cursor.execute("SELECT call_sid, caller_number, status, created_at, latitude, longitude FROM incidents WHERE status != 'dispatched' ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

# ==================== RECOMMENDATION ====================

@app.post("/recommend", response_model=List[RecommendationResponse])
def recommend_ambulance(request: RecommendRequest):
    if best_model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
        
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT latitude, longitude FROM incidents WHERE call_sid = ?", (request.call_id,))
    incident = cursor.fetchone()
    
    if not incident or incident['latitude'] is None:
        conn.close()
        raise HTTPException(status_code=404, detail="Incident location not found.")
        
    cursor.execute("SELECT ambulance_id, latitude, longitude FROM ambulances WHERE status = 'Available'")
    available_ambulances = cursor.fetchall()
    conn.close()
    
    if not available_ambulances:
        raise HTTPException(status_code=404, detail="No available ambulances.")
        
    weather = get_weather(incident['latitude'], incident['longitude'])
    used_weather_fallback = False
    if not weather:
        weather = 'Clear'
        used_weather_fallback = True
        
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
            
        road_type = 'Local Road'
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

@app.get("/ambulances/available", response_model=List[Ambulance])
def get_available_ambulances():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT ambulance_id, latitude, longitude, status FROM ambulances WHERE status = 'Available'")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

@app.post("/dispatch/{ambulance_id}")
def dispatch_ambulance(ambulance_id: str, call_sid: str = None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE ambulances SET status = 'Busy' WHERE ambulance_id = ?", (ambulance_id,))
    if call_sid:
        cursor.execute("UPDATE incidents SET status = 'dispatched' WHERE call_sid = ?", (call_sid,))
    conn.commit()
    conn.close()
    return {"message": f"Ambulance {ambulance_id} dispatched and marked as Busy."}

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
