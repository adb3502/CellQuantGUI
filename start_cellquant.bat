@echo off
title CellQuant
echo ================================================================
echo   CellQuant v3
echo ================================================================
echo.

REM Start Docker service
echo Starting CellQuant Docker service...
cd /d "%~dp0"
docker compose up
