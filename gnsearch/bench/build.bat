@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CM="C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set NJ=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja
set PATH=%NJ%;%PATH%
%CM% -S C:\dev\vk_mv\gnsearch\bench -B C:\dev\vk_mv\gnsearch\bench\build -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
%CM% --build C:\dev\vk_mv\gnsearch\bench\build
