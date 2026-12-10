@echo off
title AI Resume Screening & Recommendation Platform
echo =====================================================================
echo  AI RESUME SCREENING & JOB RECOMMENDATION PLATFORM
echo  Research by: Nakul Jain & Mannat Pal (Chitkara University, 2026)
echo =====================================================================
echo.

cd /d "%~dp0"

echo [1/3] Launching Backend Python Server...
start "AI Resume Backend Server" /min cmd /c "python app.py"

echo [2/3] Waiting for server to initialize...
timeout /t 3 /nobreak >nul

echo [3/3] Opening Dashboard in your browser...
start "" "http://127.0.0.1:5000"

echo.
echo =====================================================================
echo  Platform is running! You can access it at: http://127.0.0.1:5000
echo  If the browser doesn't open automatically, also open:
echo  "%~dp0FRONTEND_VIEW.html"
echo =====================================================================
echo.
pause
