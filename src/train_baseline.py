import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def train_baseline():
    data_path = os.path.join('data', 'ambulance_synthetic.csv')
    df = pd.read_csv(data_path)
    
    # Encode categorical features (one-hot)
    categorical_cols = ['traffic_level', 'day_type', 'weather', 'road_type']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Separate features and target
    X = df_encoded.drop('actual_time', axis=1)
    y = df_encoded['actual_time']
    
    # Train/test split (80/20, fixed random_state)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Multiple Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    # Predict
    y_pred = lr_model.predict(X_test)
    
    # Evaluate with MAE, RMSE, R²
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print("--- Linear Regression Baseline Metrics ---")
    print(f"MAE:  {mae:.2f} minutes")
    print(f"RMSE: {rmse:.2f} minutes")
    print(f"R²:   {r2:.4f}")
    
    # Save metrics to reports
    os.makedirs('reports', exist_ok=True)
    metrics_path = os.path.join('reports', 'model_metrics.md')
    with open(metrics_path, 'w') as f:
        f.write("# Model Evaluation Metrics\n\n")
        f.write("## Baseline: Linear Regression\n")
        f.write(f"- **MAE**: {mae:.2f} minutes\n")
        f.write(f"- **RMSE**: {rmse:.2f} minutes\n")
        f.write(f"- **R²**: {r2:.4f}\n\n")
    
    # Plot predicted vs. actual scatter plot and residuals
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Predicted vs Actual
    axes[0].scatter(y_test, y_pred, alpha=0.3, color='blue')
    axes[0].plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
    axes[0].set_xlabel('Actual Time (minutes)')
    axes[0].set_ylabel('Predicted Time (minutes)')
    axes[0].set_title('Predicted vs. Actual Arrival Time')
    
    # Residuals
    residuals = y_test - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.3, color='green')
    axes[1].axhline(0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted Time (minutes)')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Residuals vs. Predicted')
    
    plt.tight_layout()
    plot_path = os.path.join('reports', 'baseline_plots.png')
    plt.savefig(plot_path)
    plt.close()
    
    print(f"Metrics saved to {metrics_path}")
    print(f"Plots saved to {plot_path}")

if __name__ == '__main__':
    train_baseline()
