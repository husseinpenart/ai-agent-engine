@echo off
cd /d C:\llama
rem Only needed when you attach images. If VRAM runs out, change -ngl 99 to -ngl 0 (runs on CPU).
gllama-server.exe -m "E:\AI_Models\codingmodel\Qwen3-VL-4B-Instruct-UD-Q4_K_XL.gguf" --mmproj "E:\AI_Models\codingmodel\mmproj-F32.gguf" -c 8192 -np 1 -ngl 99 -fa on --port 8091
pause