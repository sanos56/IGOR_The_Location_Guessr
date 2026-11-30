$ErrorActionPreference = "Stop"

$scriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $scriptDirectory

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python is not available on PATH."
}

Write-Host ""
Write-Host "Dataset baseline presets"
Write-Host "1  Continuous smoke test (224, 2 epochs)"
Write-Host "2  Continuous standard (224, 20 epochs)"
Write-Host "3  S2 level 6 standard (224, 20 epochs)"
Write-Host "4  S2 level 6 384px (384, 20 epochs)"
Write-Host "5  S2 level 6 512px (512, 20 epochs)"
Write-Host "6  S2 level 8 standard (224, 20 epochs)"
Write-Host "7  Custom arguments"
Write-Host ""

$choice = Read-Host "Choose preset"

$arguments = switch ($choice) {
    "1" { @("train_baselines.py", "--mode", "continuous", "--epochs", "2", "--batch-size", "8", "--learning-rate", "1e-4", "--optimizer", "adamw", "--scheduler", "cosine") }
    "2" { @("train_baselines.py", "--mode", "continuous", "--epochs", "20", "--batch-size", "16", "--learning-rate", "1e-4", "--optimizer", "sgd", "--scheduler", "cosine") }
    "3" { @("train_baselines.py", "--mode", "s2", "--manifest", "dataset_V2_image_s2_level6_224.csv", "--epochs", "20", "--batch-size", "16", "--learning-rate", "1e-3", "--optimizer", "sgd", "--scheduler", "cosine") }
    "4" { @("train_baselines.py", "--mode", "s2", "--manifest", "dataset_V2_image_s2_level6.csv", "--epochs", "20", "--batch-size", "8", "--learning-rate", "3e-4", "--input-size", "384", "--optimizer", "adamw", "--scheduler", "cosine") }
    "5" { @("train_baselines.py", "--mode", "s2", "--manifest", "dataset_V2_image_s2_level6.csv", "--epochs", "20", "--batch-size", "4", "--learning-rate", "2.5e-4", "--input-size", "512", "--optimizer", "sgd", "--scheduler", "cosine") }
    "6" { @("train_baselines.py", "--mode", "s2", "--manifest", "dataset_V2_image_s2_level8.csv", "--epochs", "20", "--batch-size", "16", "--learning-rate", "1e-3", "--optimizer", "sgd", "--scheduler", "cosine") }
    "7" {
        $custom = Read-Host "Arguments, for example --mode s2 --epochs 5 --batch-size 8"
        return @("train_baselines.py") + ($custom -split "\s+")
    }
    default { throw "Unknown preset: $choice" }
}

try {
    & $python.Source @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Baseline training exited with code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
