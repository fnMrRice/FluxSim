@echo off
setlocal
cd /d "%~dp0.."
if not exist build mkdir build
if not exist fluxsim\bin mkdir fluxsim\bin
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS exit /b 2
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 3
cl /nologo /std:c++17 /O2 /EHsc /LD /MT /fp:precise /W4 native\solver.cpp /Fo:build\solver.obj /link /INCREMENTAL:NO /OUT:fluxsim\bin\flux_cpu.dll /IMPLIB:build\flux_cpu.lib
exit /b %errorlevel%
