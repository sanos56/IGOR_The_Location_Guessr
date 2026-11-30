$ErrorActionPreference = "Stop"

$scriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonw = Get-Command pyw -ErrorAction SilentlyContinue

if (-not $pythonw) {
    $pythonw = Get-Command pythonw -ErrorAction SilentlyContinue
}

if (-not $pythonw) {
    throw "Pythonw is not available. Install Python 3 and ensure it is on PATH."
}

Push-Location $scriptDirectory
try {
    if ($pythonw.Name -eq "pyw.exe") {
        & $pythonw.Source -3 s2_europe_explorer.py
    }
    elseif ($pythonw.Name -eq "pyw") {
        & $pythonw.Source -3 s2_europe_explorer.py
    }
    else {
        & $pythonw.Source s2_europe_explorer.py
    }
}
finally {
    Pop-Location
}
