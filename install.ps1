# Install the `jaz` console: Windows (PowerShell).
#
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/jaz-lang/jaz/main/install.ps1 | iex"
#
# What it does:
#   1. installs uv (https://docs.astral.sh/uv/) if it is not already on the machine;
#   2. runs `uv tool install jaz-lang --python 3.14`. uv downloads a standalone CPython 3.14
#      if none is present, and gives jaz its own isolated environment;
#   3. puts `jaz.exe` in a local bin directory (%USERPROFILE%\.local\bin by default) and adds
#      it to the user PATH, so `jaz` works in any new terminal with no virtualenv to activate.
#
# Options (environment variables): JAZ_VERSION, JAZ_EXTRAS, JAZ_SPEC, JAZ_PYTHON,
# JAZ_INSTALL_DIR (default %USERPROFILE%\.local\bin), JAZ_NO_MODIFY_PATH. They mean the same as in install.sh.
# Re-running the script upgrades an existing install.

$ErrorActionPreference = 'Stop'

function Say($msg) { Write-Host "jaz-install: $msg" }

$PythonVersion = if ($env:JAZ_PYTHON) { $env:JAZ_PYTHON } else { '3.14' }
# The console evaluates prompts as t-strings (PEP 750), so it refuses to start below 3.14.
# Reject an older JAZ_PYTHON before installing anything. A version this cannot parse is left to
# uv, and the check after the install still enforces the minimum.
if ($PythonVersion -match '(\d+)\.(\d+)') {
    if ([int]$Matches[1] -lt 3 -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -lt 14)) {
        throw "the jaz console needs Python 3.14 or newer, but JAZ_PYTHON is $PythonVersion"
    }
}
# uv places tool executables in UV_TOOL_BIN_DIR; pin it so `jaz` lands in a known local bin.
$InstallDir = if ($env:JAZ_INSTALL_DIR) { $env:JAZ_INSTALL_DIR } else { "$env:USERPROFILE\.local\bin" }
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$env:UV_TOOL_BIN_DIR = $InstallDir

# --- 1. uv ------------------------------------------------------------------------------
function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    # Where uv's installer puts it, whether or not this session's PATH has caught up yet.
    # UV_INSTALL_DIR comes first: uv's installer honours it, so a bootstrap run with it set
    # (and kept off PATH) puts uv there.
    $candidates = @()
    if ($env:UV_INSTALL_DIR) { $candidates += "$env:UV_INSTALL_DIR\uv.exe", "$env:UV_INSTALL_DIR\bin\uv.exe" }
    if ($env:XDG_BIN_HOME) { $candidates += "$env:XDG_BIN_HOME\uv.exe" }
    $cargo = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { "$env:USERPROFILE\.cargo" }
    $candidates += "$env:USERPROFILE\.local\bin\uv.exe", "$cargo\bin\uv.exe"
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) { return $candidate }
    }
    return $null
}

$Uv = Find-Uv
if ($Uv) {
    Say "using uv at $Uv"
} else {
    Say 'uv not found; installing it from https://astral.sh/uv'
    if ($env:JAZ_NO_MODIFY_PATH) { $env:UV_NO_MODIFY_PATH = '1' }
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $Uv = Find-Uv
    if (-not $Uv) { throw 'uv was installed but cannot be found; open a new terminal and re-run' }
}

# --- 2. jaz -----------------------------------------------------------------------------
if ($env:JAZ_SPEC) {
    $Spec = $env:JAZ_SPEC
} else {
    $Spec = 'jaz-lang'
    if ($env:JAZ_EXTRAS) { $Spec = "$Spec[$($env:JAZ_EXTRAS)]" }
    if ($env:JAZ_VERSION) { $Spec = "$Spec==$($env:JAZ_VERSION.TrimStart('v'))" }
}

Say "installing $Spec on Python $PythonVersion"
# uv's output is shown as it runs and kept, to see which executables this install provided.
# Windows PowerShell turns a native command's redirected stderr into errors, which 'Stop'
# would throw on, so the preference is relaxed for this one command.
$ErrorActionPreference = 'Continue'
$UvOutput = & $Uv tool install --upgrade --python $PythonVersion $Spec 2>&1 |
    ForEach-Object { $s = "$_"; Write-Host $s; $s }
$UvExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($UvExit -ne 0) { throw "uv tool install failed (exit $UvExit)" }
# Another tool can already provide `jaz` (an earlier install), so the check is on what uv says
# *this* install provided: `Installed <n> executable(s): <a>, <b>, ...`, printed on a reinstall too.
if (-not ($UvOutput | Where-Object { $_ -match '^Installed \d+ executables?: (.*, )?jaz(\.exe)?(,|$)' })) {
    throw "$Spec was installed but does not provide a ``jaz`` command"
}

# Success also means a `jaz` that can start: a JAZ_PYTHON uv resolves below 3.14 gives a
# console that refuses to run. `uv tool list --show-paths` prints each tool as
# `<name> v<version> (<dir>)` followed by its executables as `- <exe> (<path>)`.
$ToolLine = $null
$current = $null
foreach ($line in (& $Uv tool list --show-paths 2>$null)) {
    if ($line -match '^- jaz(\.exe)? \(') { $ToolLine = $current; break }
    if ($line -notmatch '^-') { $current = $line }
}
if (-not $ToolLine) { throw "uv does not list the tool that provides ``jaz``" }
$ToolName = ($ToolLine -split ' ')[0]
$ToolDir = $ToolLine -replace '^.*\((.*)\)\s*$', '$1'
$JazExe = Join-Path $InstallDir 'jaz.exe'
if (-not (Test-Path $JazExe)) {
    throw "``jaz`` was installed by $ToolName, but not in $InstallDir (is UV_TOOL_BIN_DIR set elsewhere?)"
}
$ToolPython = Join-Path $ToolDir 'Scripts\python.exe'
& $ToolPython -c 'import sys; sys.exit(sys.version_info < (3, 14))'
if ($LASTEXITCODE -ne 0) {
    $ToolPy = & $ToolPython -c 'import platform; print(platform.python_version())' 2>$null
    & $Uv tool uninstall $ToolName *> $null
    throw "jaz was installed on Python $ToolPy, but the console needs 3.14 or newer; it has been uninstalled"
}
& $JazExe --help *> $null
if ($LASTEXITCODE -ne 0) { throw "the installed ``jaz`` does not start; run $JazExe --help to see why" }

# --- 3. PATH ----------------------------------------------------------------------------
$BinDir = $InstallDir
if (-not $env:JAZ_NO_MODIFY_PATH) {
    & $Uv tool update-shell
    if ($LASTEXITCODE -ne 0) { Say "could not update PATH; add $BinDir to it yourself" }
}

Say "done: jaz is installed at $BinDir\jaz.exe"
if (($env:PATH -split ';') -contains $BinDir) {
    Say 'run: jaz'
} else {
    Say 'open a new terminal, then run: jaz'
}
Say 'set a provider key first, e.g. $env:OPENAI_API_KEY = "sk-..."'
Say 'upgrade later with: uv tool upgrade jaz-lang    uninstall with: uv tool uninstall jaz-lang'
