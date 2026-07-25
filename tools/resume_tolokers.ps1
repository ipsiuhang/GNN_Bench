# PowerShell 5.1 has no Tee-Object -Encoding. We must avoid mixing UTF-16
# (PS default) with the UTF-8 output Python emits, otherwise the file gets
# embedded NUL bytes (UTF-16 padding) that render as red 'null' characters.
# Solution: append via Out-File -Encoding utf8. We lose the live console
# echo, but the file stays clean UTF-8. Watch progress with:
#   Get-Content $log -Wait -Tail 5  (in a separate shell)
$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $repo) { $repo = (Get-Location).Path }
$py = if (Test-Path "$repo\.venv\Scripts\python.exe") {
    "$repo\.venv\Scripts\python.exe"
} else {
    "python"
}
$log = "$repo\gcn\optuna_runs\tolokers_phase_a.log"

Set-Location $repo
New-Item -ItemType Directory -Force -Path "$repo\gcn\optuna_runs" | Out-Null
"=== RESUME START $(Get-Date) ===" | Out-File -FilePath $log -Append -Encoding utf8
& $py -u -m gcn.sweep_optuna --dataset tolokers --device cuda 2>&1 | Out-File -FilePath $log -Append -Encoding utf8
