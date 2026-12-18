$ErrorActionPreference='Stop'
$resultWorkbookPath='F:\geoguessr\outputs\tong_hop_ket_qua_20261113\Tong_hop_tat_ca_ket_qua_20261113.xlsx'
$resultExcel=$null
$resultWorkbook=$null
$ownExcelInstance=$false
try {
    $resultExcel=New-Object -ComObject Excel.Application
    $ownExcelInstance=($resultExcel.Workbooks.Count -eq 0)
    if ($ownExcelInstance) { $resultExcel.Visible=$false }
    $resultExcel.DisplayAlerts=$false
    $resultWorkbook=$resultExcel.Workbooks.Open($resultWorkbookPath,0,$true)
    $resultExcel.CalculateFullRebuild()
    $resultSheet=$resultWorkbook.Worksheets.Item('Cao_nhat')
    $expectedResults=@(0.8682480454868515,0.9806325515280739,0.620921307505529,0.3763227513227513,0.5839341112613032)
    $observedResults=@()
    for ($resultIndex=0;$resultIndex -lt 5;$resultIndex++) {
        $cellAddress='B'+($resultIndex+7)
        $actualResult=[double]$resultSheet.Range($cellAddress).Value2
        if ([Math]::Abs($actualResult-$expectedResults[$resultIndex]) -gt 1e-12) {
            throw ('Excel recalculation mismatch at '+$cellAddress)
        }
        $observedResults+=$actualResult
    }
    $verification=@{excelRecalculation=$true;worksheets=$resultWorkbook.Worksheets.Count;newSplitWinners=$observedResults;readOnly=$resultWorkbook.ReadOnly}
    $verification | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 'F:\geoguessr\tmp\results_all_20261113\native_excel_verification.json'
    $verification | ConvertTo-Json -Depth 4
} finally {
    if ($null -ne $resultWorkbook) { $resultWorkbook.Close($false) }
    if ($null -ne $resultExcel -and $ownExcelInstance) { try { $resultExcel.Quit() } catch {} }
    if ($null -ne $resultWorkbook) { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($resultWorkbook) }
    if ($null -ne $resultExcel) { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($resultExcel) }
}
