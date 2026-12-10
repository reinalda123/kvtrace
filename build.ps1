# Build dist\kvtrace\kvtrace.exe (one folder, no console). Run from this folder.
$ErrorActionPreference = "Continue"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"
Push-Location $PSScriptRoot
try {
    & $py -m PyInstaller --noconfirm --clean --onedir --windowed --name kvtrace `
        --paths src `
        --collect-submodules skimage.measure `
        --add-data "ml\flat3x.onnx;models" `
        --exclude-module torch.utils.tensorboard --exclude-module torchvision `
        --exclude-module matplotlib --exclude-module pandas --exclude-module IPython `
        --exclude-module pytest --exclude-module pooch --exclude-module dask `
        --exclude-module scipy.io.matlab.tests --exclude-module numpy.tests `
        src\app.py 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath build.log | Select-String "ERROR|completed successfully"
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller gagal ($LASTEXITCODE)" }
} finally { Pop-Location }
