# Builds the C++ tracker and its tests with MSYS2 g++ (UCRT64). Run: .\build.ps1
$ErrorActionPreference = "Stop"
$eigen = "C:\msys64\ucrt64\include\eigen3"
$flags = @("-std=c++20", "-O3", "-march=native", "-DNDEBUG", "-Wall", "-Wextra", "-I$eigen", "-static")
New-Item -ItemType Directory -Force bin | Out-Null
g++ @flags core\main.cpp -o bin\tracker.exe
if ($LASTEXITCODE) { exit 1 }
g++ @flags core\test_core.cpp -o bin\test_core.exe
if ($LASTEXITCODE) { exit 1 }
.\bin\test_core.exe
exit $LASTEXITCODE
