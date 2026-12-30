@echo off
rem build.bat <folder> [options for CMake]: docs/BUILDING.md without an "x64 Native Tools" prompt
set vswhere="%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`%vswhere% -latest -property installationPath`) do call "%%i\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
cmake -G Ninja -B %* || exit /b 1
cmake --build %1
