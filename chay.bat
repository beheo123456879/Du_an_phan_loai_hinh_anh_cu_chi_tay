@echo off
REM Menu chay demo - luon dung Python trong .venv (khong can activate)
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set PY=%~dp0.venv\Scripts\python.exe

if not exist "%PY%" (
    echo Khong tim thay %PY%
    echo Hay tao lai moi truong: py -3.11 -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

:menu
echo.
echo ===== CHON MO HINH =====
echo  1. MobileNetV2 fine-tune  (tot nhat)
echo  2. CNN tu thiet ke
echo  3. HOG + SVM
echo  4. HOG + KNN
echo  5. HOG + Random Forest
echo  6. Giao dien Streamlit (chon mo hinh tren trinh duyet)
echo  7. Bang so sanh cac mo hinh
echo  0. Thoat
echo ========================
set CHON=
set /p CHON=Nhap so roi Enter: 

if "%CHON%"=="1" set CKPT=outputs/mobilenet_v2_finetune/best.pt
if "%CHON%"=="2" set CKPT=outputs/cnn_scratch/best.pt
if "%CHON%"=="3" set CKPT=outputs/hog_svm/model.joblib --thresh 0.4
if "%CHON%"=="4" set CKPT=outputs/hog_knn/model.joblib --thresh 0.4
if "%CHON%"=="5" set CKPT=outputs/hog_rf/model.joblib --thresh 0.4
if "%CHON%"=="0" exit /b 0

if "%CHON%"=="6" (
    echo Dang mo Streamlit... Nhan Ctrl+C de tat.
    "%PY%" -m streamlit run app/streamlit_app.py
    goto menu
)
if "%CHON%"=="7" (
    "%PY%" -m src.compare_results
    goto menu
)

if not defined CKPT (
    echo Lua chon khong hop le.
    goto menu
)
echo Dang chay %CKPT% ... (cua so webcam: q = thoat, m = oan tu ti, g = Grad-CAM)
"%PY%" -m app.demo_opencv --ckpt %CKPT%
set CKPT=
goto menu
