# PayRevive

**AI-Powered Payment Recovery & Revenue Optimization System** built as a modular monorepo.

> **Status:** Step 1 — Project Foundation (`FastAPI` backend with `GET /health` and `Next.js` + `TypeScript` landing page). Database, ML models, decision engine, and Razorpay integration are planned for later steps.

## Structure

```text
PayRevive/
├── backend/
│   ├── app/
│   │   ├── api/routes/health.py
│   │   ├── core/config.py
│   │   └── main.py
│   └── requirements.txt
├── frontend/
│   ├── src/app/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── next.config.ts
│   ├── package.json
│   └── tsconfig.json
├── .env.example
└── .gitignore
```

## Planned Stack

- **Backend:** Python 3.14 + FastAPI
- **Frontend:** Next.js (App Router) + TypeScript
- **Database:** PostgreSQL
- **ML & Explainability:** Scikit-learn, XGBoost, SHAP
- **Decision Engine:** Thompson Sampling
- **Payments:** Razorpay Test Mode
- **Infra:** GitHub + Docker

## Getting Started

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

- Health check: `http://localhost:8000/health`
- API docs: `http://localhost:8000/docs`

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

- App URL: `http://localhost:3000`
