@echo off
setlocal
rem usage: tools\nvcc_cubin.bat SRC.cu OUT.cubin [extra nvcc flags]
rem sm_86 cubin only. host compiler VS2019 (MSVC 14.29), nvcc CUDA 12.8
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" -cubin -arch=sm_86 -O3 -std=c++17 -lineinfo -Xcompiler /utf-8 %3 %4 %5 %6 %7 %8 %9 -o %2 %1
