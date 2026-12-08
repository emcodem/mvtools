# Configure + build + test with Ninja inside the VS 2022 x64 environment.
# usage: pwsh -File tools\build.ps1 [-BuildDir build] [-Config Release]
# The plugin has no GPU code (its GPU engine is the shared GPU library of an mvtools build): no CUDA needed.
param([string]$BuildDir = "build", [string]$Config = "Release")
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$cmakeDir = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"

# vcvars64.bat calls vswhere by name: put the installer folder on PATH
$env:PATH = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer;$env:PATH"
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && cd /d `"$root`" && `"$cmakeDir\cmake.exe`" -S . -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=$Config && `"$cmakeDir\cmake.exe`" --build $BuildDir && `"$cmakeDir\ctest.exe`" --test-dir $BuildDir --output-on-failure"
exit $LASTEXITCODE
