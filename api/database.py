import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'ambulance_fleet.db')

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create ambulances table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS ambulances (
        ambulance_id TEXT PRIMARY KEY,
        latitude REAL,
        longitude REAL,
        status TEXT
    )
    ''')
    
    # Create trips table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS trips (
        trip_id TEXT PRIMARY KEY,
        ambulance_id TEXT,
        predicted_time REAL,
        actual_time REAL,
        patient_latitude REAL,
        patient_longitude REAL
    )
    ''')
    
    # Create incidents table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS incidents (
        call_sid TEXT PRIMARY KEY,
        caller_number TEXT,
        status TEXT,
        created_at TEXT,
        latitude REAL,
        longitude REAL,
        accuracy REAL
    )
    ''')
    
    # Check if we need to seed
    cursor.execute('SELECT COUNT(*) FROM ambulances')
    count = cursor.fetchone()[0]
    
    if count == 0:
        sample_ambulances = [
            ('AMB-001', 40.7128, -74.0060, 'Available'),
            ('AMB-002', 40.7300, -73.9950, 'Busy'),
            ('AMB-003', 40.7500, -73.9800, 'Available'),
            ('AMB-004', 40.7800, -73.9600, 'Available'),
            ('AMB-005', 40.7000, -74.0200, 'Busy')
        ]
        cursor.executemany('''
        INSERT INTO ambulances (ambulance_id, latitude, longitude, status)
        VALUES (?, ?, ?, ?)
        ''', sample_ambulances)
        conn.commit()
        print("Database seeded with sample ambulances.")
        
    conn.close()

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

if __name__ == '__main__':
    init_db()
