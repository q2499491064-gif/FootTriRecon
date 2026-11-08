@echo off
rem Build PyTorch3D 0.7.8 from source for RTX 50-series (sm_120) on Windows.
rem Needs: VS 2022 Build Tools (C++), a CUDA 12.8 tree (see CUDA_HOME), the GPU venv with torch 2.7.1+cu128.
rem One compile job at a time (MAX_JOBS=1): the host has little free RAM; a watchdog should stop the build
rem if available memory drops under ~1.6 GB.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "CUDA_HOME=D:\LQQ\cuda-12.8"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set "TORCH_CUDA_ARCH_LIST=12.0"
set "FORCE_CUDA=1"
set "MAX_JOBS=1"
set "DISTUTILS_USE_SDK=1"
set "PYTHONUTF8=1"
set "GPY=D:\LQQ\FootTriRecon\project\A4MarkProject\environment\runtime_gpu\Scripts\python.exe"
rem Build in a copy patched for CUDA 12.8 (environment\patches\pytorch3d_0.7.8_cuda128_ushort.patch); the original source stays untouched.
rem short path on purpose: distutils mirrors the absolute source path under build\temp and MSVC fails beyond MAX_PATH
set "SRC=D:\LQQ\p3d"
set "WHEELS=D:\LQQ\FootTriRecon\project\A4MarkProject\environment\wheels_sm120"
if not exist "%WHEELS%" mkdir "%WHEELS%"
cd /d "%SRC%"
nvcc --version
cl 2>&1 | findstr /i "version"
"%GPY%" -m pip wheel --no-build-isolation --no-deps -v -w "%WHEELS%" .
exit /b %errorlevel%
