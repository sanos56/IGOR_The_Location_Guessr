$ErrorActionPreference = "Stop"

$valiDataFolder = Join-Path $PSScriptRoot "vali-data"
$valiExe = Join-Path $env:USERPROFILE ".dotnet\tools\vali.exe"

if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
    throw ".NET SDK is not available on PATH."
}

$dotnetVersion = dotnet --list-sdks | Where-Object { $_ -match "^8\." } | Select-Object -First 1
if (-not $dotnetVersion) {
    throw ".NET 8 SDK is required. Install it with: winget install --id Microsoft.DotNet.SDK.8 --exact"
}

if (-not (Test-Path $valiExe)) {
    dotnet tool install -g vali
}

New-Item -ItemType Directory -Force -Path $valiDataFolder | Out-Null
& $valiExe set-download-folder $valiDataFolder

Write-Host ""
Write-Host "Vali is ready."
Write-Host "Download Europe data:"
Write-Host "  vali download --country europe"
Write-Host "Generate the sample map:"
Write-Host "  vali generate --file `"$PSScriptRoot\Vali-Europe.json`""
