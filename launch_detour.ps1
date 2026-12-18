param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[Detour] Virtual environment not found at $venvPython" -ForegroundColor Red
    Write-Host "Create it with:"
    Write-Host "  python -m venv .venv"
    Write-Host "  .\.venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}

if ($CliArgs.Count -eq 0) {
    & $venvPython -m detour gui
} else {
    & $venvPython -m detour @CliArgs
}
exit $LASTEXITCODE
