[CmdletBinding()]
param([switch]$ForceRerun, [ValidateRange(1,16)][int]$Threads = 4)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot '.venv311\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VenvPython)) { throw 'Run reproduction/setup_cpu.ps1 first.' }
$PreviousEnv = @{}
foreach ($Key in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PYTHONUTF8')) {
    $PreviousEnv[$Key] = [Environment]::GetEnvironmentVariable($Key, 'Process')
}
$env:OMP_NUM_THREADS = "$Threads"
$env:MKL_NUM_THREADS = "$Threads"
$env:OPENBLAS_NUM_THREADS = "$Threads"
$env:PYTHONUTF8 = '1'
Push-Location $ProjectRoot
try {
    New-Item -ItemType Directory -Force -Path reproduction/logs | Out-Null
    & $VenvPython -X utf8 reproduction/prepare_data.py
    if ($LASTEXITCODE -ne 0) { throw 'Data verification failed.' }
    & $VenvPython -X utf8 reproduction/verify_contracts.py
    if ($LASTEXITCODE -ne 0) { throw 'Numerical contract checks failed.' }
    foreach ($Experiment in @('test','test_final_cpu','figure_1_cpu')) {
        $RunArguments = @('-X','utf8','scripts/run_experiment.py','-E',$Experiment,'--debug','-V')
        if ($ForceRerun) { $RunArguments += '-F' }
        $LogPath = Join-Path $PSScriptRoot "logs/$Experiment.log"
        if ((Test-Path -LiteralPath $LogPath) -and -not $ForceRerun) {
            $LogPath = Join-Path $PSScriptRoot "logs/$Experiment.resume.log"
        }
        Write-Host "Running $Experiment; log: $LogPath"
        & $VenvPython -X utf8 reproduction/run_logged.py --log $LogPath -- @RunArguments
        if ($LASTEXITCODE -ne 0) { throw "Experiment $Experiment failed; see $LogPath" }
    }
    & $VenvPython -X utf8 reproduction/summarize_results.py
    if ($LASTEXITCODE -ne 0) { throw 'Result export failed.' }
    Write-Host 'Complete: reproduction/artifacts report and metrics are ready.'
} finally {
    Pop-Location
    foreach ($Key in $PreviousEnv.Keys) {
        [Environment]::SetEnvironmentVariable($Key, $PreviousEnv[$Key], 'Process')
    }
}
