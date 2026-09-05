import pandas as pd
import numpy as np
import os

def generate_data(num_samples=10000):
    np.random.seed(42)
    
    distance_km = np.random.uniform(0.5, 50.0, num_samples)
    traffic_level = np.random.choice(['Low', 'Medium', 'Heavy'], num_samples, p=[0.4, 0.4, 0.2])
    hour = np.random.randint(0, 24, num_samples)
    day_type = np.random.choice(['Weekday', 'Weekend'], num_samples, p=[0.71, 0.29])
    weather = np.random.choice(['Clear', 'Rain', 'Storm'], num_samples, p=[0.7, 0.2, 0.1])
    road_type = np.random.choice(['Highway', 'Local Road', 'Unpaved Road'], num_samples, p=[0.3, 0.6, 0.1])
    
    # Ambulance speed depends slightly on road type and traffic
    # Base speeds
    speed_base = {'Highway': 80, 'Local Road': 50, 'Unpaved Road': 30}
    traffic_speed_penalty = {'Low': 0, 'Medium': 15, 'Heavy': 30}
    
    ambulance_speed_kmph = []
    for r, t in zip(road_type, traffic_level):
        base = speed_base[r]
        penalty = traffic_speed_penalty[t]
        speed = max(20, base - penalty + np.random.normal(0, 5)) # Add some variance, min speed 20
        ambulance_speed_kmph.append(speed)
    
    ambulance_speed_kmph = np.array(ambulance_speed_kmph)
    
    # Formula components
    base_time = (distance_km / ambulance_speed_kmph) * 60
    
    traffic_multiplier_map = {'Low': 1.0, 'Medium': 1.3, 'Heavy': 1.7}
    weather_multiplier_map = {'Clear': 1.0, 'Rain': 1.15, 'Storm': 1.35}
    road_multiplier_map = {'Highway': 0.9, 'Local Road': 1.1, 'Unpaved Road': 1.4}
    
    t_mult = np.array([traffic_multiplier_map[t] for t in traffic_level])
    w_mult = np.array([weather_multiplier_map[w] for w in weather])
    r_mult = np.array([road_multiplier_map[r] for r in road_type])
    
    actual_time_no_noise = base_time * t_mult * w_mult * r_mult
    
    # Add Gaussian noise: ~10% standard deviation
    noise = np.random.normal(0, 0.10 * actual_time_no_noise)
    actual_time = actual_time_no_noise + noise
    # Ensure no negative times
    actual_time = np.maximum(actual_time, 1.0)
    
    df = pd.DataFrame({
        'distance_km': distance_km,
        'traffic_level': traffic_level,
        'hour': hour,
        'day_type': day_type,
        'weather': weather,
        'road_type': road_type,
        'ambulance_speed_kmph': ambulance_speed_kmph,
        'actual_time': actual_time
    })
    
    return df

if __name__ == '__main__':
    df = generate_data(10000)
    
    # Save to data folder
    os.makedirs('data', exist_ok=True)
    out_path = os.path.join('data', 'ambulance_synthetic.csv')
    df.to_csv(out_path, index=False)
    
    print(f"Dataset generated with {len(df)} rows.")
    print("Saved to:", out_path)
    
    print("\n--- Summary Statistics ---")
    print(df.describe())
    
    print("\n--- Correlation with Target (actual_time) ---")
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    print(corr['actual_time'].sort_values(ascending=False))
