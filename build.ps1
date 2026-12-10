param(
    [switch]$ExcludeModel,
    [switch]$Offline
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

Push-Location $root
$hasPrevEncoded = Test-Path Env:CARGO_ENCODED_RUSTFLAGS
$prevEncodedRustflags = $env:CARGO_ENCODED_RUSTFLAGS
try {
    Write-Host "Building kvtrace v2.0 release binary (kvtrace-gui -> kvtrace.exe)..."
    $sep = [string][char]0x1f
    $rustflagsList = @()
    if ($hasPrevEncoded -and $prevEncodedRustflags) {
        $rustflagsList += ($prevEncodedRustflags -split $sep)
    } elseif ($env:RUSTFLAGS) {
        $rustflagsList += ($env:RUSTFLAGS -split '\s+' | Where-Object { $_ })
    }

    $canonicalPath = {
        param([string]$p)
        if ($p -and (Test-Path -LiteralPath $p)) {
            return (Get-Item -LiteralPath $p).FullName.TrimEnd('\', '/')
        }
        if ($p) {
            return $p.TrimEnd('\', '/')
        }
        return $null
    }

    $remapPairs = @()
    if ($env:USERPROFILE) {
        $remapPairs += @{ From = (& $canonicalPath $env:USERPROFILE); To = "~" }
    }
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } elseif ($env:USERPROFILE) { Join-Path $env:USERPROFILE ".cargo" } else { $null }
    if ($cargoHome) {
        $remapPairs += @{ From = (& $canonicalPath $cargoHome); To = ".cargo" }
    }
    $rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } elseif ($env:USERPROFILE) { Join-Path $env:USERPROFILE ".rustup" } else { $null }
    if ($rustupHome) {
        $remapPairs += @{ From = (& $canonicalPath $rustupHome); To = ".rustup" }
    }
    $remapPairs += @{ From = (& $canonicalPath $root); To = "." }

    foreach ($pair in $remapPairs) {
        if ($pair.From) {
            $rustflagsList += "--remap-path-prefix=$($pair.From)=$($pair.To)"
        }
    }
    $env:CARGO_ENCODED_RUSTFLAGS = ($rustflagsList -join $sep)

    $cargoArgs = @("build", "--release", "-p", "kvtrace-gui")
    if ($Offline) {
        $cargoArgs += "--offline"
    }
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release -p kvtrace-gui failed ($LASTEXITCODE)"
    }

    $exeSrc = Join-Path $root "target\release\kvtrace.exe"
    if (-not (Test-Path $exeSrc)) {
        throw "Missing release binary at $exeSrc"
    }

    $distDir = Join-Path $root "dist\kvtrace"
    $modelsDir = Join-Path $distDir "models"
    if (Test-Path $distDir) {
        Remove-Item -Recurse -Force $distDir
    }
    New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null

    Copy-Item -Path $exeSrc -Destination (Join-Path $distDir "kvtrace.exe") -Force

    $ortCandidates = @()
    if ($env:ORT_DYLIB_PATH) { $ortCandidates += $env:ORT_DYLIB_PATH }
    $ortCandidates += @(
        (Join-Path $root "onnxruntime.dll"),
        (Join-Path $root "models\onnxruntime.dll"),
        (Join-Path $root ".venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll")
    )
    $ortDll = $ortCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $ortDll) {
        throw "onnxruntime.dll not found (set ORT_DYLIB_PATH or place onnxruntime.dll in repo root)"
    }
    Copy-Item -Path $ortDll -Destination (Join-Path $distDir "onnxruntime.dll") -Force

    $providersShared = Join-Path (Split-Path $ortDll) "onnxruntime_providers_shared.dll"
    if (Test-Path $providersShared) {
        Copy-Item -Path $providersShared -Destination (Join-Path $distDir "onnxruntime_providers_shared.dll") -Force
    }

    if (-not $ExcludeModel) {
        $modelCandidates = @()
        if ($env:KVTRACE_MODEL_PATH) { $modelCandidates += $env:KVTRACE_MODEL_PATH }
        $modelCandidates += @(
            (Join-Path $root "models\flat3x.onnx"),
            (Join-Path $root "flat3x.onnx"),
            (Join-Path $root "ml\flat3x.onnx")
        )
        $modelSrc = $modelCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
        if (-not $modelSrc) {
            throw "flat3x.onnx not found (set KVTRACE_MODEL_PATH or place flat3x.onnx in models\)"
        }
        Copy-Item -Path $modelSrc -Destination (Join-Path $modelsDir "flat3x.onnx") -Force
    }

    $files = Get-ChildItem -Path $distDir -Recurse -File
    $totalBytes = ($files | Measure-Object -Property Length -Sum).Sum
    Write-Host "`nStaged dist\kvtrace:"
    $files | Select-Object @{n = "RelativePath"; e = { $_.FullName.Substring($distDir.Length + 1) } },
        Length,
        @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 2) } } | Format-Table -AutoSize
    Write-Host ("Total dist\kvtrace: {0} bytes ({1:N2} MB)" -f $totalBytes, ($totalBytes / 1MB))
}
finally {
    if ($hasPrevEncoded) {
        $env:CARGO_ENCODED_RUSTFLAGS = $prevEncodedRustflags
    } else {
        Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
    }
    Pop-Location
}
