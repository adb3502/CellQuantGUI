<#
.SYNOPSIS
  Builds the relocatable CellQuant engine: a standalone Python 3.12 with torch (CUDA),
  Cellpose, and the cellquant wheel installed, plus the Cellpose-SAM weights.

.PARAMETER OutDir
  Engine directory (default dist\engine, relative to cellquant-v3). The weights go
  to a sibling "models" directory.

.PARAMETER Zip
  Also produce dist\cellquant-engine.zip (engine\ and models\ at the top level),
  using the Windows built-in tar so the installer can extract it with `tar -xf`.
#>
[CmdletBinding()]
param(
    [string]$OutDir = "dist\engine",
    [switch]$Zip
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Project = Split-Path -Parent $PSScriptRoot
if (-not [System.IO.Path]::IsPathRooted($OutDir)) { $OutDir = Join-Path $Project $OutDir }
$OutDir    = [System.IO.Path]::GetFullPath($OutDir)
$DistDir   = Split-Path -Parent $OutDir
$ModelsDir = Join-Path $DistDir "models"
$WheelDir  = Join-Path $DistDir "wheel"
$ZipPath   = Join-Path $DistDir "cellquant-engine.zip"
$Tar       = Join-Path $env:SystemRoot "System32\tar.exe"   # bsdtar; Git's GNU tar cannot write zips

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe exited with code $LASTEXITCODE" }
}

# 1. A uv-managed standalone Python (never a system install: those are not relocatable).
$env:VIRTUAL_ENV = $null   # an activated venv would otherwise win uv python find
Invoke-Native uv @("python", "install", "3.12")
$PyExe = (& uv python find 3.12 --managed-python).Trim()
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PyExe)) { throw "uv could not locate a managed Python 3.12" }
$PySrc = Split-Path -Parent $PyExe
if (Test-Path (Join-Path $PySrc "pyvenv.cfg")) { throw "$PySrc is a venv, not a standalone Python" }
Write-Host "Standalone Python: $PySrc"

if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
Copy-Item -Recurse -Path $PySrc -Destination $OutDir
$Python = Join-Path $OutDir "python.exe"
if (-not (Test-Path $Python)) { throw "$Python missing after copy" }

# 2. Pinned dependencies, then the cellquant wheel (not editable).
#    --no-deps: engine-requirements.txt is the complete, pinned closure (napari/Qt are
#    deliberately absent), verified below with `uv pip check`.
Invoke-Native uv @("pip", "install", "--python", $Python, "--link-mode", "copy", "--break-system-packages", "--no-deps", "--index-strategy", "unsafe-best-match",
                   "-r", (Join-Path $PSScriptRoot "engine-requirements.txt"))

if (Test-Path $WheelDir) { Remove-Item -Recurse -Force $WheelDir }
Push-Location $Project
try { Invoke-Native uv @("build", "--wheel", "--out-dir", $WheelDir) } finally { Pop-Location }
$Wheel = Get-ChildItem $WheelDir -Filter "cellquant-*.whl" | Select-Object -First 1
if (-not $Wheel) { throw "no cellquant wheel was built" }
# The AI assistant's data files must be in the wheel (read through importlib.resources).
Add-Type -AssemblyName System.IO.Compression.FileSystem
$WheelZip = [IO.Compression.ZipFile]::OpenRead($Wheel.FullName)
try { $Entries = @($WheelZip.Entries | ForEach-Object { $_.FullName }) } finally { $WheelZip.Dispose() }
foreach ($Needed in @("cellquant/ai/kb/params.toml", "cellquant/ai/kb/concepts.toml", "cellquant/ai/kb/screens.toml",
                      "cellquant/ai/kb/params.generated.json", "cellquant/ai/kb/controls.generated.json",
                      "cellquant/ai/prompts/core.md", "cellquant/ai/providers/cli_probe.json")) {
    if ($Entries -notcontains $Needed) { throw "the wheel lacks $Needed" }
}
# The bundled sample experiment ("Try it with sample images"): README plus 2 conditions x 3 sets x 3 channels.
if ($Entries -notcontains "cellquant/samples/u2os/README.txt") { throw "the wheel lacks the sample images' README" }
$SampleTiffs = @($Entries | Where-Object { $_ -like "cellquant/samples/u2os/*/*.tif" }).Count
if ($SampleTiffs -ne 18) { throw "the wheel has $SampleTiffs sample TIFFs, expected 18" }
Invoke-Native uv @("pip", "install", "--python", $Python, "--link-mode", "copy", "--break-system-packages", "--no-deps", $Wheel.FullName)
# The only tolerated incompatibility is nellie's declared napari dependency (never imported by the engine).
$ErrorActionPreference = "Continue"   # uv reports to stderr
$Check = @(& uv pip check --python $Python 2>&1 | ForEach-Object { "$_" })
$ErrorActionPreference = "Stop"
$Problems = @($Check | Where-Object { $_ -match "^The package" -and $_ -notmatch "^The package .nellie. requires .napari" })
if ($Problems.Count -gt 0) { throw "dependency check failed:`n$($Check -join "`n")" }

# Isolation: a ._pth file makes the interpreter ignore PYTHONPATH/PYTHONHOME, the per-user site
# directory and the registry's PythonCore\...\PythonPath (an unrelated installed package, e.g.
# Modeller, can put its own directory there and it would otherwise land on the engine's sys.path).
$Dll = (Get-ChildItem $OutDir -Filter "python3*.dll" | Where-Object { $_.Name -match '^python3[0-9]+.dll$' } | Select-Object -First 1).BaseName
@("$Dll.zip", "DLLs", "Lib", ".", "Lib\site-packages", "import site") | Set-Content -Encoding ascii (Join-Path $OutDir "$Dll._pth")
# ...but a ._pth does not turn off the per-user site directory, so drop it from sys.path at startup.
@'
import site
import sys

site.ENABLE_USER_SITE = False
_user = site.getusersitepackages()
sys.path[:] = [p for p in sys.path if p != _user]
'@ | Set-Content -Encoding ascii (Join-Path $OutDir "Lib\sitecustomize.py")

# App-local VC++ 2015-2022 x64 runtime: torch's DLLs need msvcp140 & co., which a clean machine
# may lack. A copy already in the engine is kept if it is the same or newer.
$VcDlls = "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
          "msvcp140_codecvt_ids.dll", "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll", "vcomp140.dll"
foreach ($name in $VcDlls) {
    $src = Join-Path $env:SystemRoot "System32\$name"
    if (-not (Test-Path $src)) {
        if ($name -in "msvcp140.dll", "vcruntime140_1.dll") {
            throw "$name not found in $env:SystemRoot\System32: install the Microsoft Visual C++ 2015-2022 x64 Redistributable on the build machine."
        }
        Write-Warning "$name not found in System32; skipping"
        continue
    }
    $dst = Join-Path $OutDir $name
    if (Test-Path $dst) {
        if ([version](Get-Item $dst).VersionInfo.FileVersionRaw -ge [version](Get-Item $src).VersionInfo.FileVersionRaw) { continue }
    }
    Copy-Item -Force $src $dst
}

# Relocatability: console-script launchers bake the build-time interpreter path (the app only
# ever runs `python.exe -m ...`), and direct_url.json records the wheel's build-time file:// path.
Get-ChildItem (Join-Path $OutDir "Scripts") -Filter "*.exe" -ErrorAction SilentlyContinue | Remove-Item -Force
Get-ChildItem (Join-Path $OutDir "Lib\site-packages") -Filter "direct_url.json" -Recurse |
    Where-Object { (Get-Content $_.FullName -Raw) -match '"url"\s*:\s*"file:' } | Remove-Item -Force
Get-ChildItem $OutDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

# 3. Cellpose-SAM weights: copied from the user's cache, else downloaded by the new engine.
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
$Cached = Join-Path $env:USERPROFILE ".cellpose\models\cpsam"
if (Test-Path $Cached) {
    Copy-Item -Force $Cached (Join-Path $ModelsDir "cpsam")
} else {
    $env:CELLPOSE_LOCAL_MODELS_PATH = $ModelsDir
    Invoke-Native $Python @("-c", "from cellpose import models; models.cache_CPSAM_model_path()")
    Remove-Item Env:\CELLPOSE_LOCAL_MODELS_PATH
}
if (-not (Test-Path (Join-Path $ModelsDir "cpsam"))) { throw "cpsam weights missing from $ModelsDir" }

# 4. Smoke test in a scrubbed environment: no PATH/PYTHONPATH, an empty user profile (so any
#    read of ~\.cellpose would be a miss), weights only via CELLPOSE_LOCAL_MODELS_PATH.
$FakeHome = Join-Path ([System.IO.Path]::GetTempPath()) ("cq-smoke-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $FakeHome | Out-Null
try {
    $psi = [System.Diagnostics.ProcessStartInfo]::new($Python)
    $psi.Arguments = '"' + (Join-Path $PSScriptRoot "engine-smoke.py") + '"'
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.Environment.Clear()
    $psi.Environment["SystemRoot"] = $env:SystemRoot
    $psi.Environment["USERPROFILE"] = $FakeHome
    $psi.Environment["USERNAME"] = "smoke"   # torch._inductor calls getpass.getuser(), which needs it
    $psi.Environment["TEMP"] = $FakeHome
    $psi.Environment["CELLPOSE_LOCAL_MODELS_PATH"] = $ModelsDir
    $psi.Environment["CELLQUANT_DATA_DIR"] = Join-Path $FakeHome "data"
    $proc = [System.Diagnostics.Process]::Start($psi)
    $errTask = $proc.StandardError.ReadToEndAsync()   # drain stderr concurrently or a chatty child deadlocks
    $out = $proc.StandardOutput.ReadToEnd(); $err = $errTask.Result
    $proc.WaitForExit()
    if ($proc.ExitCode -ne 0) { throw "engine smoke test failed (exit $($proc.ExitCode)):`n$out`n$err" }
    Write-Host "Smoke test OK: $out"
} finally {
    Remove-Item -Recurse -Force $FakeHome -ErrorAction SilentlyContinue
}

if ($Zip) {
    if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
    Invoke-Native $Tar @("-a", "-c", "-f", $ZipPath, "-C", $DistDir, "engine", "models")
    Write-Host ("Wrote {0} ({1:N2} GB)" -f $ZipPath, ((Get-Item $ZipPath).Length / 1GB))
}
Write-Host "Engine ready: $OutDir"
