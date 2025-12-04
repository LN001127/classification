@echo off
REM 在ml conda环境中运行训练脚本
call conda activate ml
python utils\train.py
pause











