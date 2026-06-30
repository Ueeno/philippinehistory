@echo off
cd /d %~dp0
py -3.12 -m pip install -r requirements.txt
if not exist chatbot_model.h5 py -3.12 train_chatbot.py
py -3.12 app.py
pause
