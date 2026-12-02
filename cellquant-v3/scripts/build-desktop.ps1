<#
.SYNOPSIS
  Builds the CellQuant desktop installer: dist\CellQuant-Setup-<version>.exe, to be
  shipped next to dist\cellquant-engine.zip.

.PARAMETER SkipInstall
  Skip `npm ci` (use the node_modules already present). `npm ci` deletes node_modules and
  fails with EPERM while an editor or dev server has files in it loaded.

.PARAMETER SkipEngine
  Do not rebuild the engine; use the existing dist\cellquant-engine.zip (error if absent).
#>
[CmdletBinding()]
param(
    [switch]$SkipEngine,
    [switch]$SkipInstall
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Project   = Split-Path -Parent $PSScriptRoot
$Frontend  = Join-Path $Project "frontend"
$Desktop   = Join-Path $Project "desktop"
$DistDir   = Join-Path $Project "dist"
$ZipPath   = Join-Path $DistDir "cellquant-engine.zip"
$StartTime = Get-Date
$env:PATH  = "$env:USERPROFILE\.cargo\bin;$env:PATH"

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') exited with code $LASTEXITCODE" }
}

# Fail early, before the long builds.
if ($SkipEngine -and -not (Test-Path -LiteralPath $ZipPath)) {
    throw "-SkipEngine needs an existing $ZipPath; run scripts\build-engine.ps1 -Zip first (or omit -SkipEngine)."
}

# 1. Frontend (the Tauri build also runs `npm run build` via beforeBuildCommand).
Push-Location $Frontend
try { if (-not $SkipInstall) { Invoke-Native npm @("ci") }; Invoke-Native npm @("run", "build") } finally { Pop-Location }

# 2. Engine zip.
if (-not $SkipEngine) {
    # build-engine.ps1 throws on failure ($ErrorActionPreference = Stop); do not rely on
    # $LASTEXITCODE of a script call.
    try { & (Join-Path $PSScriptRoot "build-engine.ps1") -Zip }
    catch { throw "build-engine.ps1 failed: $($_.Exception.Message)" }
    if (-not (Test-Path -LiteralPath $ZipPath)) { throw "build-engine.ps1 did not produce $ZipPath" }
    if ((Get-Item -LiteralPath $ZipPath).LastWriteTime -lt $StartTime) {
        throw "$ZipPath was not rewritten by this run; the engine build did not complete."
    }
}

# 3. Installer.
Push-Location $Desktop
try { if (-not $SkipInstall) { Invoke-Native npm @("ci") }; Invoke-Native npm @("run", "tauri", "build") } finally { Pop-Location }

# 4. Collect.
$Version = (Get-Content -Raw (Join-Path $Desktop "src-tauri\tauri.conf.json") | ConvertFrom-Json).version
$Setup = Get-ChildItem (Join-Path $Desktop "src-tauri\target\release\bundle\nsis") -Filter "*-setup.exe" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $Setup) { throw "No NSIS setup exe found under src-tauri\target\release\bundle\nsis" }
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
$Out = Join-Path $DistDir "CellQuant-Setup-$Version.exe"
Copy-Item -Force -LiteralPath $Setup.FullName -Destination $Out

Write-Host ""
foreach ($f in @($Out, $ZipPath)) {
    Write-Host ("{0}  ({1:N1} MB)" -f $f, ((Get-Item -LiteralPath $f).Length / 1MB))
}
Write-Host "Ship both files together; run the setup exe as administrator."
