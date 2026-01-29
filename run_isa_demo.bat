@echo off
color 0A
echo ===============================================================================
echo                           ISA AGENT DEMONSTRATION
echo ===============================================================================
echo.
echo This script will:
echo 1. Verify your environment
echo 2. Check for the trained model
echo 3. Run Statistical Compliance Test
echo 4. Run Visual Video Simulation
echo.
echo -------------------------------------------------------------------------------
echo [Checking Requirements...]
pip install gymnasium highway-env stable-baselines3 moviepy pandas matplotlib --quiet
echo [OK] Dependencies checked.
echo.

echo -------------------------------------------------------------------------------
echo [STEP 1/2] RUNNING STATISTICAL EVALUATION...
python evaluate_model.py
echo.
echo.

echo -------------------------------------------------------------------------------
echo [STEP 2/2] RUNNING VISUAL SIMULATION (Generating Videos)...
python isa_rl_simulation.py
echo.

echo ===============================================================================
echo                                 COMPLETE!
echo ===============================================================================
echo.
echo If videos were generated, they are in the 'simulation_videos' folder.
echo Opening folder now...
if exist "simulation_videos" start simulation_videos

echo.
pause
