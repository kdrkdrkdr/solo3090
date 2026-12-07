@echo off
rem Build every CUDA kernel (sm_86 cubin) the engine loads.
rem usage: tools\build_cubins.bat [OUT_DIR, default build]
rem needs: CUDA 12.8 nvcc and Visual Studio 2019 build tools (paths in tools\nvcc_cubin.bat)
cd /d "%~dp0.."
set OUT=%1
if "%OUT%"=="" set OUT=build
if not exist %OUT% mkdir %OUT%
for %%k in (attn_int4 dmm glue lmhead step w4a8) do (
  echo [build] %%k
  call tools\nvcc_cubin.bat csrc\%%k.cu %OUT%\%%k.cubin || exit /b 1
)
echo done: %OUT%
