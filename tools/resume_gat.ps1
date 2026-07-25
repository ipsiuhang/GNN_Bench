# Parameterized UTF-8 resume wrapper for any GAT sweep.
#
# Why this script exists
# ----------------------
# PowerShell 5.1's Tee-Object does not support -Encoding utf8. When the
# Python process writes UTF-8 stdout, Tee-Object writes UTF-16LE to the
# log file, embedding NUL bytes (the UTF-16 padding) that render as red
# "null" characters in any UTF-8 viewer. Using Out-File -Encoding utf8
# instead avoids the issue but suppresses live console echo; watch
# progress with `Get-Content $log -Wait -Tail 5` in a separate shell.
#
# Usage
# -----
#   powershell -ExecutionPolicy Bypass `
#       -File tools/resume_gat.ps1 -Dataset cora
#
# Idempotent: if the dataset's study already has phase_a_done set, the
# tuning harness short-circuits to a zero-trial summary and exits 0.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $Dataset,

    [string] $Device = 'cuda'
)

$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $repo) { $repo = (Get-Location).Path }
$py = if (Test-Path "$repo\.venv\Scripts\python.exe") {
    "$repo\.venv\Scripts\python.exe"
} else {
    "python"
}
$log = "$repo\gat\optuna_runs\${Dataset}_phase_a.log"

Set-Location $repo
New-Item -ItemType Directory -Force -Path "$repo\gat\optuna_runs" | Out-Null
New-Item -ItemType Directory -Force -Path "$repo\gat\optuna_runs\jsonl" | Out-Null

"=== GAT RESUME START $Dataset $(Get-Date) ===" | Out-File -FilePath $log -Append -Encoding utf8
& $py -u -m gat.sweep_optuna --dataset $Dataset --device $Device 2>&1 |
    Out-File -FilePath $log -Append -Encoding utf8
