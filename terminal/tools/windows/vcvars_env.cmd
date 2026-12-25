@echo off
setlocal EnableExtensions

set "VCVARS="
if defined NOTENSOR_VCVARS (
    if exist "%NOTENSOR_VCVARS%" set "VCVARS=%NOTENSOR_VCVARS%"
)

if not defined VCVARS (
    for %%W in (
        "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
        "%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
    ) do (
        if not defined VCVARS if exist "%%~W" (
            for /f "usebackq delims=" %%I in (`"%%~W" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do (
                if not defined VCVARS if exist "%%~I\VC\Auxiliary\Build\vcvars64.bat" (
                    set "VCVARS=%%~I\VC\Auxiliary\Build\vcvars64.bat"
                )
            )
        )
    )
)

if not defined VCVARS (
    for %%R in ("%ProgramFiles(x86)%" "%ProgramFiles%") do (
        for %%Y in (18 2022) do (
            for %%E in (BuildTools Community Professional Enterprise) do (
                if not defined VCVARS if exist "%%~R\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                    set "VCVARS=%%~R\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvars64.bat"
                )
            )
        )
    )
)

if not defined VCVARS (
    echo vcvars_env.cmd: ERROR - Visual Studio C++ Build Tools ^(vcvars64.bat^) not found. 1>&2
    echo Install them with: 1>&2
    echo   winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended" 1>&2
    echo Or set NOTENSOR_VCVARS to the full path of your vcvars64.bat. 1>&2
    exit /b 1
)

endlocal & set "FOUND_VCVARS=%VCVARS%"
call "%FOUND_VCVARS%" >nul 2>&1
if errorlevel 1 (
    echo vcvars_env.cmd: ERROR - "%FOUND_VCVARS%" failed to initialize the x64 MSVC environment. 1>&2
    exit /b 1
)
set
