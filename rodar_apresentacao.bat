@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

set PY=
py -3 --version >nul 2>&1
if not errorlevel 1 set PY=py -3& goto :achou
python --version >nul 2>&1
if not errorlevel 1 set PY=python& goto :achou
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do if exist "%%D\python.exe" set PY="%%D\python.exe"
if defined PY goto :achou

echo Python nao foi encontrado neste computador.
where winget >nul 2>&1
if errorlevel 1 goto :sem_python
choice /m "Instalar o Python 3.12 agora (precisa de internet)"
if errorlevel 2 goto :sem_python
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist %PY% goto :sem_python
echo.

:achou
%PY% -c "import numpy, pandas, matplotlib, scipy, sklearn, openpyxl" >nul 2>&1
if errorlevel 1 (
    echo Instalando bibliotecas necessarias...
    %PY% -m pip install numpy pandas matplotlib scipy scikit-learn openpyxl
    echo.
)

if not exist saida mkdir saida
echo Gerando imagens na pasta saida...
%PY% projeto_av3_clusterizacao.py > "saida\log_treinamento.txt" 2>&1
if errorlevel 1 (
    echo [ERRO] Falha ao gerar as imagens. Veja o arquivo saida\log_treinamento.txt
    pause
    exit /b 1
)
echo Imagens geradas na pasta saida.
echo.

%PY% projeto_av3_clusterizacao.py --classificar DadosExel/novos_municipios_exemplo.xlsx

echo.
pause
exit /b 0

:sem_python
echo.
echo [ERRO] Instale o Python 3 em https://www.python.org/downloads/
echo        marcando a opcao "Add python.exe to PATH", e rode este arquivo de novo.
pause
exit /b 1
