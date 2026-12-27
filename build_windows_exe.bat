@echo off
pip install pyinstaller
pyinstaller --onefile --windowed --name cml-studio cml_app.py
echo Built dist\cml-studio.exe
