# SwiftAid

<p align="center">
  <img src="./docs/readme-hero.svg" width="100%" alt="SwiftAid — Ambulance ETA prediction &amp; dispatch support" />
</p>

<p align="center">
  <a href="#core-features--zero-manual-entry-design">Core Features &amp; Zero-Manual-Entry Design</a> &nbsp;·&nbsp; <a href="#system-architecture">System Architecture</a> &nbsp;·&nbsp; <a href="#how-to-run-locally">How to Run Locally</a>
</p>

**Intelligent ambulance arrival-time prediction and dispatch assistance.**

SwiftAid is a machine-learning-powered decision-support tool that helps emergency medical dispatchers choose the most suitable available ambulance. It predicts the estimated time of arrival (ETA) for each ambulance in the fleet, recommending the fastest option while leaving the final dispatch decision to a human operator.

## Contents

- [Core Features & Zero-Manual-Entry Design](#core-features--zero-manual-entry-design)
- [Machine Learning Approach](#machine-learning-approach)
- [System Architecture](#system-architecture)
- [Directory Structure](#directory-structure)
- [How to Run Locally](#how-to-run-locally)
- [Limitations & Disclaimers](#limitations--disclaimers)

## Core Features & Zero-Manual-Entry Design
Time is critical in an emergency. SwiftAid is built with a **Zero-Manual-Entry** critical path:
- **Automated Location:** The system simulates receiving a patient's coordinates directly from telecom emergency location services (e.g., E911).
- **Live Weather & Traffic:** The backend automatically fetches live weather data (via Open-Meteo) and live traffic/routing data to build the predictive feature vector. 
- **Graceful Fallbacks:** If external APIs time out or fail, the system instantly falls back to Haversine straight-line distance and neutral weather conditions, ensuring a recommendation is never delayed.
- **Fast Predictions:** The ML model evaluates all available ambulances and ranks them in milliseconds.
- **One-Click Dispatch:** The dispatcher simply reviews the ranked list and clicks "Dispatch" to assign the ambulance and mark it as busy in the database.

## Machine Learning Approach
This project frames ETA prediction as a **Supervised Regression** problem. 
We utilize a **Gradient Boosting Regressor** (`scikit-learn`), which outperformed standard Multiple Linear Regression by natively capturing the non-linear, multiplicative effects of traffic congestion and severe weather on travel times. 
*Note: Due to a lack of usable real-world dispatch data with correlated features, the model is trained on a highly realistic **synthetic dataset** generated specifically for this prototype.*

## System Architecture
- **Frontend Dashboard:** Plain HTML/JS/CSS interface for lightning-fast loading and simplicity.
- **Backend API:** Built with **FastAPI** to handle concurrent API requests, prediction processing, and database interactions.
- **Database:** **SQLite** manages the real-time state of the ambulance fleet (`Available`/`Busy`) and logs completed trips for future model retraining.
- **ML Pipeline:** Pre-trained Gradient Boosting model exported via `joblib`, loaded into memory on server startup.

## Directory Structure
```text
SwiftAid/
├── api/
│   ├── database.py       # SQLite DB initialization and seeding
│   └── main.py           # FastAPI server and core endpoints
├── data/                 # SQLite database and synthetic training CSV
├── frontend/
│   └── index.html        # Dispatcher Dashboard UI
├── models/               # Saved best_model.pkl (not tracked in Git)
├── reports/              # Model metrics, comparison tables, and plots
├── src/                  
│   ├── generate_synthetic_data.py # Data generation script
│   ├── train_baseline.py          # Linear Regression baseline script
│   └── train_comparison.py        # Advanced model training script
├── run.bat               # 1-click startup script for Windows
└── README.md             # Project documentation
```

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/i-am-abhinash/SwiftAid.git
   cd SwiftAid
   ```

2. **Set up a Python Virtual Environment (Recommended):**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install fastapi uvicorn pandas numpy scikit-learn matplotlib pydantic
   ```
   *(Note: The `models` folder and `.pkl` file are generated locally by the training scripts.)*

4. **Train the Model (First Time Only):**
   ```bash
   python src/generate_synthetic_data.py
   python src/train_comparison.py
   ```

5. **Start the System:**
   For Windows users, simply double-click the `run.bat` file in the project root. This will automatically start the FastAPI server on port 8000 and open the Dispatcher Dashboard in your default web browser.
   
   Alternatively, run the server manually:
   ```bash
   python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
   Then open `frontend/index.html` in your browser.

## Limitations & Disclaimers
- **Decision Support Only:** This system assists but *does not replace* the human dispatcher.
- **Synthetic Training Data:** The model must be retrained on genuine local dispatch logs before deployment in a real city.
- **Unpredictable Anomalies:** The system cannot account for sudden road closures, active accidents, or major anomalies occurring *after* dispatch.
