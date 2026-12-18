$ErrorActionPreference='Stop'
$resultWorkbookPath='F:\geoguessr\outputs\tong_hop_ket_qua_20261117\Tong_hop_tat_ca_ket_qua_20261117.xlsx'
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
    $expectedResults=@(0.876998933901919,0.9827647476901208,0.6431823491865656,0.41741622574955906,0.6132639724189239)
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
    $verification | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 'F:\geoguessr\tmp\results_all_20261117\native_excel_verification.json'
    $verification | ConvertTo-Json -Depth 4
} finally {
    if ($null -ne $resultWorkbook) { $resultWorkbook.Close($false) }
    if ($null -ne $resultExcel -and $ownExcelInstance) { try { $resultExcel.Quit() } catch {} }
    if ($null -ne $resultWorkbook) { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($resultWorkbook) }
    if ($null -ne $resultExcel) { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($resultExcel) }
}
