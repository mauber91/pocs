<#
.SYNOPSIS
    Launch the local Trackio web dashboard or run Trackio CLI commands for all POCs.

.EXAMPLES
    .\tools\dashboard.ps1
    .\tools\dashboard.ps1 --project tiny-text-to-sql
    .\tools\dashboard.ps1 status
    .\tools\dashboard.ps1 list runs --project tiny-text-to-sql
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$env:TRACKIO_DIR = Join-Path $RepoRoot ".trackio"

if (-not (Test-Path $env:TRACKIO_DIR)) {
    New-Item -ItemType Directory -Path $env:TRACKIO_DIR -Force | Out-Null
}

Write-Host "[Trackio] Storage: $env:TRACKIO_DIR" -ForegroundColor Cyan

if ($args.Count -eq 0) {
    & trackio show --no-footer
} elseif ($args[0] -like "-*") {
    & trackio show --no-footer @args
} else {
    & trackio @args
}
