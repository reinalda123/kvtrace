# Build dist\installer\kvtrace-<version>-setup.exe from dist\kvtrace with Inno Setup 6 (ISCC).
# The version is read from APP_VERSION in src\app.py. Run build.ps1 first if the exe is out of date.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") | ? { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 (ISCC.exe) not found" }
if (-not (Test-Path "$root\dist\kvtrace\kvtrace.exe")) { throw "dist\kvtrace\kvtrace.exe missing: run build.ps1 first" }
$ver = ([regex]::Match((Get-Content "$root\src\app.py" -Raw), 'APP_VERSION\s*=\s*"([^"]+)"')).Groups[1].Value
Write-Host "kvtrace $ver -> installer"
& $iscc "/DAppVersion=$ver" "$PSScriptRoot\kvtrace.iss"
if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }
Get-Item "$root\dist\installer\kvtrace-$ver-setup.exe" | Select-Object FullName, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } }
