[CmdletBinding()]
param(
    [ValidateSet('Review','Validate','RunStage2')][string]$Action = 'Review',
    [ValidateRange(1,16)][int]$Threads = 4,
    [switch]$RefreshReports,
    [string]$DocumentPython = ''
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot '.venv311/Scripts/python.exe'
$PreviousEnv = @{}
foreach ($Key in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PYTHONUTF8')) {
    $PreviousEnv[$Key] = [Environment]::GetEnvironmentVariable($Key, 'Process')
}
Push-Location $ProjectRoot
try {
    if ($Action -eq 'Review') {
        $DashboardPath = Join-Path $ProjectRoot '课题成果入口.html'
        if (-not (Test-Path -LiteralPath $DashboardPath)) { throw 'Dashboard missing; run Validate first.' }
        Invoke-Item -LiteralPath $DashboardPath
        return
    }
    if (-not (Test-Path -LiteralPath $VenvPython)) { throw 'Run reproduction/setup_cpu.ps1 first.' }
    $env:OMP_NUM_THREADS = "$Threads"
    $env:MKL_NUM_THREADS = "$Threads"
    $env:OPENBLAS_NUM_THREADS = "$Threads"
    $env:PYTHONUTF8 = '1'
    & $VenvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency check failed.' }
    & (Join-Path $PSScriptRoot 'run_cpu.ps1') -Threads $Threads
    if ($Action -eq 'RunStage2') {
        & $VenvPython -X utf8 reproduction/prepare_uci_collection.py
        if ($LASTEXITCODE -ne 0) { throw 'UCI preparation failed.' }
    }
    if (Test-Path -LiteralPath reproduction/artifacts/uci_collection_manifest.json) {
        & $VenvPython -X utf8 reproduction/validate_uci_collection.py
        if ($LASTEXITCODE -ne 0) { throw 'Actual UCI loading checks failed; use RunStage2 to prepare missing files.' }
    }
    & $VenvPython -X utf8 reproduction/audit_pipeline.py
    if ($LASTEXITCODE -ne 0) { throw 'Experiment inventory failed.' }
    if ($Action -eq 'RunStage2') {
        & $VenvPython -X utf8 reproduction/run_baselines.py
        if ($LASTEXITCODE -ne 0) { throw 'Baseline runs failed.' }
        & $VenvPython -X utf8 reproduction/run_stage2.py --threads $Threads
        if ($LASTEXITCODE -ne 0) { throw 'Stage two stopped at an unmet condition. Inspect logs and resume after resolving it.' }
    }
    $FullResultDirectory = Join-Path $ProjectRoot 'results/figure_1_cpu_full'
    $FullResultCount = @(Get-ChildItem -LiteralPath $FullResultDirectory -Filter metrics.pkl -Recurse -ErrorAction SilentlyContinue).Count
    if ($FullResultCount -eq 50) {
        & $VenvPython -X utf8 reproduction/summarize_stage2.py
        if ($LASTEXITCODE -ne 0) { throw 'Full Figure 1 validation/export failed.' }
        & $VenvPython -X utf8 reproduction/verify_stage2_models.py --threads $Threads
        if ($LASTEXITCODE -ne 0) { throw 'Saved-model prediction/objective validation failed.' }
    } elseif ($Action -eq 'RunStage2') {
        throw "Expected 50 local result files, found $FullResultCount."
    } else {
        Write-Host "Local Figure 1 results: $FullResultCount/50. Existing published summaries are snapshots; use RunStage2 to generate local models."
    }
    if ($RefreshReports) {
        if (-not $DocumentPython) {
            $KnownDocumentPython = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
            if (Test-Path -LiteralPath $KnownDocumentPython) { $DocumentPython = $KnownDocumentPython }
            else { throw 'Supply -DocumentPython with a Python interpreter containing python-docx. PDF export also requires local Microsoft Word.' }
        }
        # Preserve the frozen first-stage advisor snapshot on later refreshes.
        $StageOne = Join-Path $ProjectRoot 'reproduction/reports/阶段一_环境文献与小规模复现_20261127.docx'
        if (-not (Test-Path -LiteralPath $StageOne)) {
            & $DocumentPython -X utf8 reproduction/build_reports.py --stage 1
            if ($LASTEXITCODE -ne 0) { throw 'First-stage report generation failed.' }
            & (Join-Path $PSScriptRoot 'export_reports.ps1') -ReportFilter '阶段一_*.docx'
        }
        & $DocumentPython -X utf8 reproduction/build_reports.py --stage 2
        if ($LASTEXITCODE -ne 0) { throw 'Second-stage report generation failed.' }
        & (Join-Path $PSScriptRoot 'export_reports.ps1') -ReportFilter '阶段二_*.docx'
    }
    & $VenvPython -X utf8 reproduction/build_dashboard.py
    if ($LASTEXITCODE -ne 0) { throw 'Dashboard generation failed.' }
    if ($FullResultCount -eq 50 -and @(Get-ChildItem -LiteralPath reproduction/reports -Filter '阶段二_*.pdf' -ErrorAction SilentlyContinue).Count -gt 0) {
        & $VenvPython -X utf8 reproduction/verify_delivery.py
        if ($LASTEXITCODE -ne 0) { throw 'Advisor handoff structural validation failed.' }
    }
    Write-Host 'Validation and requested work complete. Open the project dashboard and reports.'
} finally {
    Pop-Location
    foreach ($Key in $PreviousEnv.Keys) {
        [Environment]::SetEnvironmentVariable($Key, $PreviousEnv[$Key], 'Process')
    }
}
