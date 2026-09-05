import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def train_comparison():
    data_path = os.path.join('data', 'ambulance_synthetic.csv')
    df = pd.read_csv(data_path)
    
    # Separate features and target
    X = df.drop('actual_time', axis=1)
    y = df['actual_time']
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define preprocessing
    categorical_cols = ['traffic_level', 'day_type', 'weather', 'road_type']
    numeric_cols = ['distance_km', 'hour', 'ambulance_speed_kmph']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ]
    )
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    best_model_name = None
    best_r2 = -float('inf')
    best_pipeline = None
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('regressor', model)])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Evaluate
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        results.append({'Model': name, 'MAE': mae, 'RMSE': rmse, 'R²': r2})
        
        print(f"--- {name} ---")
        print(f"MAE:  {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R²:   {r2:.4f}\n")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_pipeline = pipeline
            
    # Save comparison table
    results_df = pd.DataFrame(results)
    
    os.makedirs('reports', exist_ok=True)
    comparison_path = os.path.join('reports', 'model_comparison.md')
    with open(comparison_path, 'w', encoding='utf-8') as f:
        f.write("# Model Comparison\n\n")
        f.write("| Model | MAE | RMSE | R² |\n")
        f.write("|---|---|---|---|\n")
        for _, row in results_df.iterrows():
            f.write(f"| {row['Model']} | {row['MAE']:.2f} | {row['RMSE']:.2f} | {row['R²']:.4f} |\n")
        
    print(f"Comparison saved to {comparison_path}")
    print(f"\nBest Model: {best_model_name} with R²: {best_r2:.4f}")
    
    # Save the best model
    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', 'best_model.pkl')
    joblib.dump(best_pipeline, model_path)
    print(f"Best model pipeline saved to {model_path}")

if __name__ == '__main__':
    train_comparison()
