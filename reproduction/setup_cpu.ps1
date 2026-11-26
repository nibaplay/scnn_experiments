[CmdletBinding()]
param([string]$Python311 = '')
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot '.venv311\Scripts\python.exe'
Push-Location $ProjectRoot
try {
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        if ($Python311) {
            & $Python311 -m venv .venv311
        } elseif (Get-Command py -ErrorAction SilentlyContinue) {
            & py -3.11 -m venv .venv311
        } else {
            $KnownPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'
            if (-not (Test-Path -LiteralPath $KnownPython)) {
                throw 'Python 3.11 was not found. Install it, then use -Python311 with its full path.'
            }
            & $KnownPython -m venv .venv311
        }
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.11 environment.' }
    }
    & $VenvPython -X utf8 -c "import sys; assert sys.version_info[:2] == (3,11), sys.version"
    if ($LASTEXITCODE -ne 0) { throw 'This snapshot requires Python 3.11.' }
    & $VenvPython -X utf8 -m pip install -r reproduction/requirements-win-cpu.lock.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & $VenvPython -X utf8 -m pip install --no-deps -e .
    if ($LASTEXITCODE -ne 0) { throw 'Project installation failed.' }
    & $VenvPython -X utf8 -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency check failed.' }
    Write-Host 'Environment ready. Run reproduction/run_cpu.ps1 next.'
} finally { Pop-Location }
