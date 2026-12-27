@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
set "DEST=build\tissue"
if not exist "%DEST%" mkdir "%DEST%" || exit /b 1
set "VS="
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS exit /b 2
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 3
cl /nologo /std:c++17 /O2 /EHsc /MT /fp:precise /W4 /LD research\tissue\solid.cpp /Fo:%DEST%\solid.obj /link /INCREMENTAL:NO /OUT:%DEST%\solid.dll /IMPLIB:%DEST%\solid.lib
exit /b %errorlevel%
