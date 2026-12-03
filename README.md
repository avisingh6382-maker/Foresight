# FORESIGHT — AI-Powered Personal Finance Intelligence System

FORESIGHT transforms personal financial transaction ledgers into structured, forward-looking intelligence using trained scikit-learn pipelines, statistical forecasting/anomaly models, deterministic daily cash-flow simulation, and an executive React dashboard.

## Project Structure

- `src/`: Core analytical & simulation modules (`forecasting/`, `recurring/`, `nudge/`, `cashflow/`, `planner/`)
- `models/`: Trained `LinearSVC` expense classifier, K-Means monthly/weekly clustering bundles, and forecasting metadata/bundles
- `data/`: Raw transaction ledger (`data/raw/Daily Household Transactions.csv`), feedback CSVs, and validation reports (`data/predictions/`)
- `notebooks/`: Staged EDA, ML training, and chronological validation notebooks (`01`–`11`)
- `backend/`: FastAPI inference & analytics REST API (`backend/main.py`, `backend/services.py`)
- `frontend/`: React + TypeScript + Tailwind CSS + Recharts dark obsidian executive UI

## Running FORESIGHT

### Production / Single-Server Mode (FastAPI serving built React SPA)
```powershell
.\start_foresight.ps1
```
Then open `http://127.0.0.1:8000`.

### Development Mode (Hot-Reload Frontend + FastAPI API)
Terminal 1 (Backend):
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```
Terminal 2 (Frontend):
```powershell
cd frontend
npm run dev
```
