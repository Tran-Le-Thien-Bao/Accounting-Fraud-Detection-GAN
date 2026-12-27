@echo off
cd /d "%~dp0"
chcp 65001 >nul
echo =====================================================
echo   FRAUD DETECTION - IE105
echo   Financial Transaction Fraud Detection
echo =====================================================
echo.

:: Kiem tra Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python chua duoc cai dat. Vui long cai Python 3.8+
    pause
    exit /b
)

:: Menu chon buoc
echo Chon buoc muon chay:
echo   [1] Cai thu vien (requirements.txt)
echo   [2] Step 1 - EDA + Baseline model
echo   [3] Step 2 - CTGAN sinh du lieu
echo   [4] Step 3 - So sanh mo hinh
echo   [5] Step 4 - SHAP explainability
echo   [6] Chay tat ca tu dau (Step 1 -^> 4)
echo   [7] Khoi dong Web App
echo   [0] Thoat
echo.
set /p choice="Nhap lua chon: "

if "%choice%"=="1" goto install
if "%choice%"=="2" goto step1
if "%choice%"=="3" goto step2
if "%choice%"=="4" goto step3
if "%choice%"=="5" goto step4
if "%choice%"=="6" goto runall
if "%choice%"=="7" goto webapp
if "%choice%"=="0" goto end
goto end

:install
echo.
echo [*] Dang cai thu vien...
pip install -r requirements.txt
echo [OK] Cai xong!
pause
goto menu_again

:step1
echo.
echo [*] Chay Step 1: EDA + Baseline model...
python step1_data_processing.py
echo.
echo [OK] Step 1 hoan thanh! Ket qua luu trong thu muc outputs/
pause
goto menu_again

:step2
echo.
echo [*] Chay Step 2: CTGAN sinh du lieu fraud...
echo [!] Luu y: Step nay mat 5-15 phut tuy may.
python step2_ctgan.py
echo.
echo [OK] Step 2 hoan thanh!
pause
goto menu_again

:step3
echo.
echo [*] Chay Step 3: So sanh mo hinh baseline vs GAN-augmented...
python step3_model_comparison.py
echo.
echo [OK] Step 3 hoan thanh!
pause
goto menu_again

:step4
echo.
echo [*] Chay Step 4: SHAP Explainability...
python step4_shap.py
echo.
echo [OK] Step 4 hoan thanh!
pause
goto menu_again

:runall
echo.
echo [*] Chay toan bo pipeline...
echo.
echo --- Step 1: EDA + Baseline ---
python step1_data_processing.py
if errorlevel 1 ( echo [ERROR] Step 1 that bai. & pause & goto end )

echo.
echo --- Step 2: CTGAN ---
python step2_ctgan.py
if errorlevel 1 ( echo [ERROR] Step 2 that bai. & pause & goto end )

echo.
echo --- Step 3: So sanh mo hinh ---
python step3_model_comparison.py
if errorlevel 1 ( echo [ERROR] Step 3 that bai. & pause & goto end )

echo.
echo --- Step 4: SHAP ---
if exist step4_shap.py (
    python step4_shap.py
) else (
    echo [SKIP] step4_shap.py chua co.
)

echo.
echo =====================================================
echo   PIPELINE HOAN THANH! Ket qua trong thu muc outputs/
echo =====================================================
pause
goto end

:webapp
echo.
echo [*] Khoi dong Web App tai http://localhost:8000
cd web_app
start http://localhost:8000
uvicorn app:app --reload --port 8000
cd ..
goto end

:menu_again
cls
goto start_label

:start_label
@echo off
chcp 65001 >nul
echo =====================================================
echo   FRAUD DETECTION - IE105
echo =====================================================
echo.
echo Chon buoc muon chay:
echo   [1] Cai thu vien (requirements.txt)
echo   [2] Step 1 - EDA + Baseline model
echo   [3] Step 2 - CTGAN sinh du lieu
echo   [4] Step 3 - So sanh mo hinh
echo   [5] Step 4 - SHAP explainability
echo   [6] Chay tat ca tu dau (Step 1 -^> 4)
echo   [7] Khoi dong Web App
echo   [0] Thoat
echo.
set /p choice="Nhap lua chon: "

if "%choice%"=="1" goto install
if "%choice%"=="2" goto step1
if "%choice%"=="3" goto step2
if "%choice%"=="4" goto step3
if "%choice%"=="5" goto step4
if "%choice%"=="6" goto runall
if "%choice%"=="7" goto webapp
if "%choice%"=="0" goto end
goto end

:end
echo.
echo Tam biet!
pause
