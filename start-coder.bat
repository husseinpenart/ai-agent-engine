@echo off
cd /d C:\llama
gllama-server.exe -m "E:\AI_Models\codingmodel\Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf" --jinja -c 16384 -np 1 -ngl 99 --n-cpu-moe 48 -fa on -t 6 --port 8090
pause