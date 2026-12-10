$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
$iscc = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $iscc) { throw "Inno Setup 6 (ISCC.exe) not found" }
if (-not (Test-Path "$root\dist\kvtrace\kvtrace.exe")) {
    throw "dist\kvtrace\kvtrace.exe missing: run build.ps1 first"
}
if (-not (Test-Path "$root\dist\kvtrace\onnxruntime.dll")) {
    throw "dist\kvtrace\onnxruntime.dll missing: run build.ps1 first"
}

$cargoToml = Get-Content "$root\Cargo.toml" -Raw
$m = [regex]::Match($cargoToml, '(?m)^version\s*=\s*"([^"]+)"')
if (-not $m.Success) { throw "Could not parse version from Cargo.toml" }
$ver = $m.Groups[1].Value

Write-Host "kvtrace $ver -> installer"
& $iscc "/DAppVersion=$ver" "$PSScriptRoot\kvtrace.iss"
if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }

Get-Item "$root\dist\installer\kvtrace-$ver-setup.exe" |
    Select-Object FullName, Length, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 2) } }
