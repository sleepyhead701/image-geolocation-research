$ErrorActionPreference = 'Stop'
$reportDocx = 'F:\geoguessr\output\nckh_tong_hop_20261113\Bao_cao_NCKH_cap_nhat_20261113.docx'
$qaDirectory = 'F:\geoguessr\tmp\nckh_progress_20261113\render'
New-Item -ItemType Directory -Force -Path $qaDirectory | Out-Null
$qaPdf = Join-Path $qaDirectory 'report.pdf'
$reportWord = $null
$reportDocument = $null
$quitOwnInstance = $false
try {
    $reportWord = New-Object -ComObject Word.Application
    $quitOwnInstance = ($reportWord.Documents.Count -eq 0)
    if ($quitOwnInstance) { $reportWord.Visible = $false }
    $reportWord.DisplayAlerts = 0
    $reportDocument = $reportWord.Documents.Open($reportDocx, $false, $true, $false)
    $reportDocument.Repaginate()
    $reportDocument.ExportAsFixedFormat($qaPdf, 17)
    Write-Output ('Exported PDF: ' + $qaPdf)
    Write-Output ('Pages: ' + $reportDocument.ComputeStatistics(2))
} finally {
    if ($null -ne $reportDocument) { $reportDocument.Close(0) }
    if ($null -ne $reportWord -and $quitOwnInstance) {
        try { $reportWord.Quit() } catch { Write-Output 'Word export instance already exited.' }
    }
    if ($null -ne $reportDocument) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($reportDocument) }
    if ($null -ne $reportWord) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($reportWord) }
}
