<#
.SYNOPSIS
  Verifies the installer hook logic without administrator rights: runs the exact tar and
  icacls command lines from desktop\src-tauri\nsis\hooks.nsh against temp paths with
  spaces, and (when 7-Zip is available) checks the built setup exe.
#>
[CmdletBinding()]
param(
    [string]$SetupExe
)
$ErrorActionPreference = "Stop"
$Project = Split-Path -Parent $PSScriptRoot
$Hooks   = Join-Path $Project "desktop\src-tauri\nsis\hooks.nsh"
$Tar     = Join-Path $env:SystemRoot "System32\tar.exe"
$Icacls  = Join-Path $env:SystemRoot "System32\icacls.exe"
$fail = 0
function Assert([bool]$ok, [string]$what) {
    if ($ok) { Write-Host "PASS  $what" } else { Write-Host "FAIL  $what"; $script:fail++ }
}

$Root = Join-Path ([System.IO.Path]::GetTempPath()) ("cq installer test " + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $Root | Out-Null
try {
    # The hook must contain the command shapes tested below.
    $hookText = Get-Content -Raw $Hooks
    Assert ($hookText.Contains('-xf "$EXEDIR\${CQ_ZIP}" -C "$INSTDIR"')) "hooks.nsh uses: tar -xf <zip> -C <instdir>"
    Assert ($hookText.Contains('/grant "*S-1-5-32-545:(OI)(CI)M" /C /Q')) "hooks.nsh grants *S-1-5-32-545:(OI)(CI)M /C /Q"
    Assert (-not ($hookText -match "icacls[^\r\n]*\s/T\b")) "hooks.nsh icacls grant has no /T"
    Assert ($hookText.Contains('0x400')) "hooks.nsh refuses a reparse-point data folder"
    Assert (-not ($hookText -match 'CellQuant\\(models|logs)')) "hooks.nsh creates no ProgramData models/logs"

    # Fake engine zip, built the same way as build-engine.ps1.
    $Dist = Join-Path $Root "dist dir"
    New-Item -ItemType Directory -Force -Path (Join-Path $Dist "engine"), (Join-Path $Dist "models\cpsam") | Out-Null
    Set-Content (Join-Path $Dist "engine\python.exe") "dummy"
    Set-Content (Join-Path $Dist "models\cpsam\weights") "dummy"
    $Zip = Join-Path $Root "setup dir\cellquant-engine.zip"
    New-Item -ItemType Directory -Force -Path (Split-Path $Zip) | Out-Null
    & $Tar -a -c -f $Zip -C $Dist engine models
    Assert ($LASTEXITCODE -eq 0 -and (Test-Path $Zip)) "built fake engine zip"

    # Exact extraction command line from the hook (paths contain spaces).
    $Inst = Join-Path $Root "Program Files\CellQuant"
    New-Item -ItemType Directory -Force -Path $Inst | Out-Null
    & $Tar -xf $Zip -C $Inst
    Assert ($LASTEXITCODE -eq 0) "tar -xf exits 0"
    Assert (Test-Path (Join-Path $Inst "engine\python.exe")) "engine\python.exe extracted"
    Assert (Test-Path (Join-Path $Inst "models\cpsam\weights")) "models\cpsam extracted"

    # Exact icacls command line from the hook, read back.
    $Data = Join-Path $Root "Program Data\CellQuant"
    New-Item -ItemType Directory -Force -Path $Data | Out-Null
    & $Icacls $Data /grant "*S-1-5-32-545:(OI)(CI)M" | Out-Null
    Assert ($LASTEXITCODE -eq 0) "icacls inheritable grant exits 0"
    $Data2 = Join-Path $Root "Program Data 2\CellQuant"
    New-Item -ItemType Directory -Force -Path $Data2 | Out-Null
    & $Icacls $Data2 /grant "*S-1-5-32-545:(OI)(CI)M" /C /Q | Out-Null
    Assert ($LASTEXITCODE -eq 0) "icacls /C /Q grant (as in hooks.nsh) exits 0"
    Set-Content (Join-Path $Data2 "later.db") "x"
    $fileAcl = (& $Icacls (Join-Path $Data2 "later.db")) -join "`n"
    Assert ($fileAcl.Contains('BUILTIN\Users:(I)(M)')) "file created afterwards inherits Modify for Users"
    $acl = (& $Icacls $Data) -join "`n"
    Assert ($acl.Contains('BUILTIN\Users:(OI)(CI)(M)')) "ACL shows BUILTIN\Users:(OI)(CI)(M)"

    # Built setup exe, when 7-Zip and an exe are available.
    if (-not $SetupExe) {
        $cand = Get-ChildItem (Join-Path $Project "dist") -Filter "CellQuant-Setup-*.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cand) { $SetupExe = $cand.FullName }
    }
    $sevenZip = (Get-Command 7z.exe -ErrorAction SilentlyContinue).Source
    if (-not $sevenZip) { $sevenZip = @("$env:ProgramFiles\7-Zip\7z.exe", "${env:ProgramFiles(x86)}\7-Zip\7z.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1 }
    if ($SetupExe -and $sevenZip) {
        $listing = (& $sevenZip l $SetupExe) -join "`n"
        Assert ($listing -match 'CellQuant\.exe') "setup exe contains CellQuant.exe"
    } else {
        Write-Host "SKIP  setup exe inspection (needs 7-Zip and a built setup exe)"
    }
} finally {
    Remove-Item -Recurse -Force -LiteralPath $Root -ErrorAction SilentlyContinue
}
if ($fail) { Write-Host "$fail check(s) failed"; exit 1 }
Write-Host "All checks passed"
