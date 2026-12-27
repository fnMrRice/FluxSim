@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if not exist build mkdir build || exit /b 1
set "VS="
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS exit /b 2
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 3
cl /nologo /std:c++17 /O2 /EHsc /MT /fp:precise /W4 /LD native\tissue_xpbd.cpp /Fo:build\tissue_xpbd.obj /link /INCREMENTAL:NO /OUT:build\tissue_xpbd.dll /IMPLIB:build\tissue_xpbd.lib
exit /b %errorlevel%
