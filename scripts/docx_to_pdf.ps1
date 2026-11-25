# Export .docx files to PDF with Microsoft Word (for layout checks).
# Usage: powershell -File scripts\docx_to_pdf.ps1 paper\J1_manuscript.docx [more.docx ...]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Files)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    foreach ($f in $Files) {
        $in = (Resolve-Path $f).Path
        $out = [System.IO.Path]::ChangeExtension($in, ".pdf")
        $doc = $word.Documents.Open($in, $false, $true)
        $doc.SaveAs2($out, 17)
        $doc.Close($false)
        Write-Output "pdf: $out"
    }
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
