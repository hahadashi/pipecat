# Run once per checkout, and again after dependency changes.
param([string]$Python = $env:PYTHON)

$ErrorActionPreference = 'Stop'
$venv = Join-Path $PSScriptRoot '..\..\.venv'
$runtime = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtime -PathType Leaf)) {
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
& $runtime -B -X utf8 (Join-Path $PSScriptRoot 'check-env.py') --setup
exit $LASTEXITCODE
