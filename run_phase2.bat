@echo off
title AI-Assisted Radiology System
echo ==========================================
echo Starting AI Radiology System (Phase 2)
echo ==========================================
echo.

echo Starting FastAPI Backend...
cd backend
start cmd /k "python -m uvicorn main:app --reload"
cd ..

echo Starting React Frontend...
cd frontend
start cmd /k "npm run dev"
cd ..

echo.
echo Both servers have been launched in separate windows!
echo.
echo Backend API Docs: http://127.0.0.1:8000/docs
echo Frontend Web UI:  http://localhost:5173
echo.
pause
