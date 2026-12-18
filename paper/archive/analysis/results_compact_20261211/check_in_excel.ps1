$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = Split-Path -Parent (Split-Path -Parent $taskRoot)
$target = Join-Path $workspace 'outputs/tong_hop_ket_qua_20261211/Tong_hop_ket_qua_GeoGuessr_20261211.xlsx'
$receipt = Get-Content -LiteralPath (Join-Path $taskRoot 'build_receipt.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$data = Get-Content -LiteralPath (Join-Path $taskRoot 'workbook_data.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$excel = $null
$book = $null
$testBook = $null
try {
    $excel = New-Object -ComObject Excel.Application
    $excel.Visible = $false
    $excel.DisplayAlerts = $false
    $excel.AskToUpdateLinks = $false
    $excel.AutomationSecurity = 3
    $book = $excel.Workbooks.Open($target, 0, $false)
    $excel.Calculation = 2
    $excel.Iteration = $true
    $excel.MaxIterations = 100
    $excel.MaxChange = 0.001
    $excel.CalculateFullRebuild()
    $summary = $book.Worksheets.Item('Tong_hop')
    $geo = $book.Worksheets.Item('GeoGuessr')
    $expectedBest = 65.28757056427338
    if ([Math]::Abs([double]$summary.Range('I5').Value2 - $expectedBest) -gt 1e-10) { throw 'Best mean differs in Excel' }
    if ([Math]::Abs([double]$summary.Range('F12').Value2 - $expectedBest) -gt 1e-10) { throw 'Summary link differs in Excel' }
    if ([Math]::Abs([double]$summary.Range('J12').Value2 - 0.959990602012482) -gt 1e-10) { throw 'Baseline delta differs in Excel' }
    $cr = $data.geo | Where-Object { $_.id -eq 'pilot_cr' }
    $crBase = $data.geo | Where-Object { $_.id -eq 'pilot_base' }
    $cue = $data.geo | Where-Object { $_.id -eq 'pilot_cue' }
    $cueBase = $data.geo | Where-Object { $_.id -eq 'release406' }
    $expectedCR = 100 * ($cr.mean.macro_f1_supported - $crBase.mean.macro_f1_supported)
    $expectedCue = 100 * ($cue.mean.macro_f1_supported - $cueBase.mean.macro_f1_supported)
    if ([Math]::Abs([double]$summary.Range('J34').Value2 - $expectedCR) -gt 1e-10) { throw 'CR matched delta differs in Excel' }
    if ([Math]::Abs([double]$summary.Range('J36').Value2 - $expectedCue) -gt 1e-10) { throw 'Cue matched delta differs in Excel' }
    $jobDate = [DateTime]::FromOADate([double]$book.Worksheets.Item('Jobs_sau_13_11').Range('F8').Value2).ToString('yyyy-MM-ddTHH:mm:ss')
    if ($jobDate -ne '2026-11-13T12:58:30') { throw "Server wall-clock changed: $jobDate" }
    $summary.PageSetup.PaperSize = 8
    $summary.PageSetup.PrintArea = '$B$2:$K$71'
    $summary.Activate()
    $summary.Range('B2').Select()
    $excel.ActiveWindow.ScrollRow = 1
    $excel.ActiveWindow.ScrollColumn = 1
    $book.Save()
    $pdf = Join-Path $taskRoot 'summary_print_check.pdf'
    $summary.ExportAsFixedFormat(0, $pdf)
    $copy = Join-Path $taskRoot 'formula_mutation_test.xlsx'
    $book.SaveCopyAs($copy)
    $book.Close($false)
    $book = $null
    $finalHash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash
    $testBook = $excel.Workbooks.Open($copy, 0, $false)
    $testGeo = $testBook.Worksheets.Item('GeoGuessr')
    $testSummary = $testBook.Worksheets.Item('Tong_hop')
    $fullRow = $receipt.geoRows.full_final
    $cell = $testGeo.Range("J$fullRow")
    $cell.Value2 = [double]$cell.Value2 + 1.0
    $excel.CalculateFullRebuild()
    if ([Math]::Abs([double]$testSummary.Range('I5').Value2 - ($expectedBest + 1)) -gt 1e-10) { throw 'MAX headline did not update' }
    if ([Math]::Abs([double]$testSummary.Range('F12').Value2 - ($expectedBest + 1)) -gt 1e-10) { throw 'Summary did not update' }
    if ([Math]::Abs([double]$testSummary.Range('J12').Value2 - 1.959990602012482) -gt 1e-10) { throw 'Delta did not update' }
    $testBook.Close($false)
    $testBook = $null
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $finalHash) { throw 'Disposable test modified final file' }
    $result = @{
        native_excel_opened_without_repair = $true
        recalculation_verified = $true
        headline_best_mean = $expectedBest
        baseline_delta_pp = 0.959990602012482
        matched_CR_and_cue_deltas_verified = $true
        server_local_dates_preserved = $true
        disposable_input_change_propagated_to_headline_summary_and_delta = $true
        final_unchanged_by_disposable_test = $true
        print_preview_pdf = $pdf
        final_sha256 = $finalHash.ToLowerInvariant()
    }
    $result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $taskRoot 'native_excel_verification.json') -Encoding UTF8
    $result | ConvertTo-Json -Depth 5
}
finally {
    if ($null -ne $testBook) { $testBook.Close($false) }
    if ($null -ne $book) { $book.Close($false) }
    if ($null -ne $excel) { $excel.Quit(); [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($excel) }
}
