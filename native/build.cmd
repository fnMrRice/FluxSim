@echo off
setlocal
cd /d "%~dp0.."
if not exist build mkdir build
set "OBJ=build"
set "DEST=fluxsim\bin"
if /i "%~1"=="--simdtest" (
  set "OBJ=build\simdtest"
  set "DEST=build\simdtest"
)
if not exist "%DEST%" mkdir "%DEST%"
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS exit /b 2
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 3
set "FLAGS=/nologo /std:c++17 /O2 /EHsc /MT /fp:precise /W4"
cl %FLAGS% /c /arch:SSE2 /DFLUX_ISA=1 native\edge_simd.cpp /Fo:%OBJ%\sse2.obj || exit /b 4
cl %FLAGS% /c /arch:SSE2 /DFLUX_ISA=8 native\edge_simd.cpp /Fo:%OBJ%\sse41.obj || exit /b 4
cl %FLAGS% /c /arch:AVX2 /DFLUX_ISA=2 native\edge_simd.cpp /Fo:%OBJ%\avx2.obj || exit /b 4
cl %FLAGS% /c /arch:AVX512 /DFLUX_ISA=4 native\edge_simd.cpp /Fo:%OBJ%\avx512.obj || exit /b 4
cl %FLAGS% /LD /arch:SSE2 native\solver.cpp /Fo:%OBJ%\solver.obj %OBJ%\sse2.obj %OBJ%\sse41.obj %OBJ%\avx2.obj %OBJ%\avx512.obj /link /INCREMENTAL:NO /OUT:%DEST%\flux_cpu.dll /IMPLIB:%OBJ%\flux_cpu.lib
exit /b %errorlevel%
