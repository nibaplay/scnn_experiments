[CmdletBinding()]
param([string]$ReportDirectory, [string]$ReportFilter = '*.docx')
if (-not $ReportDirectory) { $ReportDirectory = Join-Path $PSScriptRoot 'reports' }
$ErrorActionPreference = 'Stop'
$ReportWord = $null
try {
    $ReportWord = New-Object -ComObject Word.Application
    $ReportWord.Visible = $false
    $ReportWord.DisplayAlerts = 0
    $ReportFiles = @(Get-ChildItem -LiteralPath $ReportDirectory -Filter $ReportFilter)
    if ($ReportFiles.Count -eq 0) { throw 'No matching Word reports found for PDF export.' }
    foreach ($ReportFile in $ReportFiles) {
        $ReportDocument = $null
        try {
            $ReportDocument = $ReportWord.Documents.Open($ReportFile.FullName, $false, $true)
            $ReportDocument.Repaginate()
            $ReportPDF = [System.IO.Path]::ChangeExtension($ReportFile.FullName, '.pdf')
            $ReportDocument.ExportAsFixedFormat($ReportPDF, 17)
            Write-Output "Exported $ReportPDF"
        } finally {
            if ($null -ne $ReportDocument) {
                $ReportDocument.Close(0)
                [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($ReportDocument)
            }
        }
    }
} finally {
    if ($null -ne $ReportWord) {
        $ReportWord.Quit()
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($ReportWord)
    }
}
