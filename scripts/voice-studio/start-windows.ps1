# Usage: .\start-windows.ps1 [-Port 7860] [-NoBrowser]
param(
    [ValidateRange(1, 65535)][int]$Port = 7860,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$runtime = Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtime -PathType Leaf)) {
    & (Join-Path $PSScriptRoot 'setup-windows.ps1') -PythonOnly
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$options = @('--start', '--port', $Port)
if ($NoBrowser) { $options += '--no-browser' }
& $runtime -B -X utf8 (Join-Path $PSScriptRoot 'check-env.py') @options
exit $LASTEXITCODE
