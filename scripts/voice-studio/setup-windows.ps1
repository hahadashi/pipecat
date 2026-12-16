# Usage: .\setup-windows.ps1 [-BraveOnly | -PythonOnly]
param(
    [string]$Python = $env:PYTHON,
    [switch]$BraveOnly,
    [switch]$PythonOnly
)

$ErrorActionPreference = 'Stop'
$venv = Join-Path $PSScriptRoot '..\..\.venv'
$runtime = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtime -PathType Leaf)) {
    if ($BraveOnly) {
        throw 'Run setup-windows.ps1 first to create the Python environment.'
    }
    if ($Python) {
        & $Python -m venv $venv
    } elseif (Get-Command py.exe -ErrorAction SilentlyContinue) {
        & py.exe -3.12 -m venv $venv
    } elseif (Get-Command python.exe -ErrorAction SilentlyContinue) {
        & python.exe -m venv $venv
    } else {
        throw 'Install Python 3.12 x64 or specify -Python with the path to python.exe.'
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$options = @('--setup')
if ($BraveOnly) { $options += '--brave-only' }
if ($PythonOnly) { $options += '--python-only' }
& $runtime -B -X utf8 (Join-Path $PSScriptRoot 'check-env.py') @options
exit $LASTEXITCODE
