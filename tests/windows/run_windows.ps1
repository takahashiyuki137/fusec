# run_windows.ps1 - fusec built and run natively on Windows with the Microsoft C compiler, compared with Linux.
#
#   pwsh -ExecutionPolicy Bypass -File tests/windows/run_windows.ps1 [-Ref DIR] [-Work DIR] [-VcVars FILE]
#                                                                     [-Python EXE] [-LinuxPython EXE]
#   (PowerShell 7; Windows PowerShell 5.1 runs it too: powershell instead of pwsh)
#
# What is checked (the comparisons are made by tests/windows/windows_check.py, which describes them in full):
#   1. which files of src/ compile unchanged with cl /std:c11 /O2 /W4. A note, not a test: src/circ.c cannot
#      (it computes with C99 complex numbers, which cl does not provide) and src/scan.c needs <dirent.h>.
#   2. fusec.exe built by cl from the unchanged src/ except circ.c, with /utf-8 (the sources are UTF-8), with
#      tests/windows/compat/dirent.h and dirent_win.c (the directory functions that src/scan.c uses) and with
#      tests/windows/compat/circ_unavailable.c in place of src/circ.c. 'fusec scan' on the Python files of the
#      tree and the compiler commands on the models without a circuit must give exactly what fusec gives on
#      Linux; a model with a circuit must be refused.
#   3. the library form of the eight models with reference checksums in tests/run_tests.sh, compiled by cl into
#      DLLs (/O2 /fp:precise; tests/windows/compat/fz_msvc.h for the GCC extensions used in runtime/; the fz_h_*
#      functions exported with a .def file) and driven from Python with the shots recorded on Linux: the final
#      state must be the reference one.
#   4. the wasm32 modules of closed_loop and vqe_spsa, built on Linux, run here with wasmtime: same final state.
#   Notes only: what 'fusec build --cc cl' does, and the first errors of cl on the stand-alone program of
#   'minimal' (runtime/fz_main.inc and the simulator backend; Linux only, not expected to build).
# How: the tree is copied to WORK\tree, one cmd file sets up the compiler (vcvars64.bat) and runs every cl
# command, then tests/windows/windows_check.py compares the results with those of the Linux half (REF).
#
# Needs: Windows with Visual Studio or its Build Tools (the C compiler); Python 3, with the package wasmtime for
# step 4 (skipped without it); the results of the Linux half. Either make them first, in the Linux tree after make,
#     python3 tests/windows/windows_check.py linux DIR
# and pass -Ref DIR, or start this script from the tree inside WSL (\\wsl.localhost\<distro>\...): it then runs
# that command itself through wsl.exe (with -LinuxPython, default python3) and writes the results to WORK\ref.
# WORK (default %TEMP%\fusec_windows_check) must be new, or one made by an earlier run; nothing is written
# outside it. Paths must be ASCII. Exit status 0 when nothing differs.
param(
    [string]$Ref = '',
    [string]$Work = '',
    [string]$VcVars = '',
    [string]$Python = '',
    [string]$LinuxPython = 'python3'
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2

$Root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if (-not $Work) { $Work = Join-Path ([IO.Path]::GetTempPath()) 'fusec_windows_check' }
New-Item -ItemType Directory -Force $Work | Out-Null
$Work = (Resolve-Path $Work).ProviderPath
$marker = Join-Path $Work '.fusec_windows_check'
if (-not (Test-Path $marker) -and @(Get-ChildItem -Force $Work).Count -gt 0) {
    throw "$Work is not empty and was not made by this script; give another -Work"
}
Set-Content -Path $marker -Value 'made by tests/windows/run_windows.ps1' -Encoding ascii
$own = @('tree', 'bin', 'dll', 'unchanged', 'program', 'build_probe', 'build.cmd', 'builds.json', 'cl.txt')
if (-not $Ref) { $own += 'ref' }
foreach ($n in $own) {
    $p = Join-Path $Work $n
    if (Test-Path $p) { Remove-Item -Recurse -Force $p }
}

# the tree, as the Linux half read it
$T = Join-Path $Work 'tree'
New-Item -ItemType Directory -Force $T | Out-Null
foreach ($d in 'src', 'runtime', 'examples', 'tests', 'tools', 'bench', 'bridges') {
    Copy-Item -Recurse -Force (Join-Path $Root $d) (Join-Path $T $d)
}
Copy-Item -Force (Join-Path $Root 'Makefile') (Join-Path $T 'Makefile')
Get-ChildItem -Recurse -Directory -Force $T -Filter '__pycache__' | Remove-Item -Recurse -Force

# the Linux half
if (-not $Ref) {
    if ($Root -notmatch '^\\\\wsl(\.localhost|\$)\\([^\\]+)(\\.*)?$') {
        throw 'give -Ref DIR (made in the Linux tree with: python3 tests/windows/windows_check.py linux DIR), or start this script from the tree inside WSL'
    }
    $distro = $Matches[2]
    $lroot = '/'
    if ($Matches[3]) { $lroot = $Matches[3] -replace '\\', '/' }
    $Ref = Join-Path $Work 'ref'
    New-Item -ItemType Directory -Force $Ref | Out-Null
    $lref = (& wsl.exe -d $distro --exec wslpath -u $Ref | Out-String).Trim()
    Write-Output "Linux half, in ${distro}:${lroot}: $LinuxPython tests/windows/windows_check.py linux $lref"
    & wsl.exe -d $distro --cd $lroot --exec $LinuxPython tests/windows/windows_check.py linux $lref
    if ($LASTEXITCODE -ne 0) { throw "the Linux half failed (exit status $LASTEXITCODE)" }
}
$Ref = (Resolve-Path $Ref).ProviderPath
if (-not (Test-Path (Join-Path $Ref 'manifest.json'))) { throw "$Ref has no manifest.json: not made by windows_check.py linux" }

# the compiler
if (-not $VcVars) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $vs = @(& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
        if ($vs.Count -gt 0 -and $vs[0]) { $VcVars = Join-Path $vs[0] 'VC\Auxiliary\Build\vcvars64.bat' }
    }
    if (-not $VcVars -or -not (Test-Path $VcVars)) {
        $found = @(Get-ChildItem -ErrorAction SilentlyContinue "$env:ProgramFiles\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
            "${env:ProgramFiles(x86)}\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" | Sort-Object FullName -Descending)
        if ($found.Count -gt 0) { $VcVars = $found[0].FullName }
    }
}
if (-not $VcVars -or -not (Test-Path $VcVars)) { throw 'vcvars64.bat of Visual Studio was not found; give -VcVars' }
if (($Work + $Ref + $VcVars) -match '[^\x20-\x7e]') { throw 'the paths of WORK, REF and vcvars64.bat must be ASCII (they go into a cmd file)' }

$C = Join-Path $T 'tests\windows\compat'
$S = Join-Path $T 'src'
$R = Join-Path $T 'runtime'
$U = Join-Path $Work 'unchanged'
$B = Join-Path $Work 'bin'
$D = Join-Path $Work 'dll'
$P = Join-Path $Work 'program'
$Q = Join-Path $Work 'build_probe'
New-Item -ItemType Directory -Force $U, $B, $D, $P, $Q | Out-Null
$sources = @(Get-ChildItem (Join-Path $S '*.c') | Sort-Object Name | ForEach-Object { $_.BaseName })
$models = @((Get-Content -Raw (Join-Path $Ref 'manifest.json') | ConvertFrom-Json).lib.PSObject.Properties | ForEach-Object { $_.Name })
$exports = @(Select-String -Path (Join-Path $R 'fz_host.inc') -Pattern 'FZ_EXPORT\((fz_h_\w+)\)' | ForEach-Object { $_.Matches[0].Groups[1].Value } | Select-Object -Unique)
Set-Content -Path (Join-Path $D 'fz_h.def') -Value (@('EXPORTS') + @($exports | ForEach-Object { "    $_" })) -Encoding ascii
$progModel = @($models | Where-Object { Test-Path (Join-Path $Ref "lib\${_}_prog.c") } | Sort-Object { $_ -ne 'minimal' }) | Select-Object -First 1

# (each status line is written as '>>file echo NAME CODE': in 'echo NAME 2>>file' the 2 would name a file handle)
$cmd = @('@echo off', "call `"$VcVars`" >nul 2>nul", 'set VSLANG=1033', "cl > `"$Work\cl.txt`" 2>&1")
$cmd += "cd /d `"$U`""
foreach ($n in $sources) {
    $cmd += "cl /nologo /std:c11 /O2 /W4 /c `"$S\$n.c`" /Fo`"$n.obj`" > `"$n.log`" 2>&1"
    $cmd += ">>status.txt echo $n %ERRORLEVEL%"
}
$partial = @($sources | Where-Object { $_ -ne 'circ' } | ForEach-Object { "`"$S\$_.c`"" }) + "`"$C\dirent_win.c`"" + "`"$C\circ_unavailable.c`""
$cmd += "cd /d `"$B`""
$cmd += "cl /nologo /std:c11 /O2 /W4 /utf-8 /I`"$C`" /I`"$S`" $($partial -join ' ') /Fe`"fusec.exe`" > build.log 2>&1"
$cmd += '>>status.txt echo partial %ERRORLEVEL%'
$cmd += "cd /d `"$D`""
foreach ($m in $models) {
    $cmd += "cl /nologo /std:c11 /O2 /fp:precise /W4 /LD /DFZ_MATH_PORTABLE /FI`"$C\fz_msvc.h`" /I`"$R`" `"$Ref\lib\$m.c`" `"$R\ports_host.c`" /Fe`"$m.dll`" /link /DEF:fz_h.def > `"$m.log`" 2>&1"
    $cmd += ">>status.txt echo $m %ERRORLEVEL%"
}
if ($progModel) {
    $cmd += "cd /d `"$P`""
    $cmd += "cl /nologo /std:c11 /O2 /W4 /DFZ_MATH_PORTABLE /FI`"$C\fz_msvc.h`" /I`"$R`" `"$Ref\lib\${progModel}_prog.c`" `"$R\backend_sim.c`" `"$R\ports_loopback.c`" /Fe`"$progModel.exe`" > program.log 2>&1"
    $cmd += ">>status.txt echo program %ERRORLEVEL%"
}
$cmd += "if not exist `"$B\fusec.exe`" goto end"
$cmd += "cd /d `"$T`""
$cmd += "set FUSEC_HOME=$T"
$cmd += "`"$B\fusec.exe`" build tests/fan_eq.fz --cc cl -o `"$Q\fan_eq_cl`" > `"$Q\build_cl.log`" 2>&1"
$cmd += ">>`"$Q\status.txt`" echo build_cl %ERRORLEVEL%"
$cmd += ':end'
$cmdFile = Join-Path $Work 'build.cmd'
Set-Content -Path $cmdFile -Value $cmd -Encoding ascii
Write-Output "compiling with cl: $($sources.Count) files of src/ one by one, fusec.exe, $($models.Count) DLLs, one program ($VcVars)"
& cmd.exe /d /c $cmdFile
if ($LASTEXITCODE -ne 0) { Write-Output "note: the cmd file ended with status $LASTEXITCODE" }

# what the compiler said (its messages come in the console code page)
$enc = [Console]::OutputEncoding
function Read-Lines([string]$file) { # one line per pipeline object; nothing for a missing file
    if (Test-Path $file) { [IO.File]::ReadAllLines($file, $enc) }
}
function Read-Status([string]$file) {
    $h = @{}
    if (Test-Path $file) {
        foreach ($l in Get-Content $file) {
            $k, $v = $l.Trim() -split ' ', 2
            $h[$k] = [int]$v
        }
    }
    return $h
}
function Get-Errors([string]$log, [int]$max) {
    $out = @()
    foreach ($l in Read-Lines $log) {
        if ($l -match 'error [A-Z]+[0-9]+') {
            $out += ($l.Trim() -replace '^.*[\\/](?=[^\\/]*\([0-9]+\)\s*:)', '')
            if ($out.Count -ge $max) { break }
        }
    }
    return , $out
}
function Get-First([string]$log) {
    $e = Get-Errors $log 1
    if ($e.Count -gt 0) { return $e[0] }
    return ''
}
function Get-Warnings([string]$log) {
    if (-not (Test-Path $log)) { return '' }
    $codes = @(Select-String -Path $log -Pattern 'warning (C[0-9]+)' | ForEach-Object { $_.Matches[0].Groups[1].Value })
    return (@($codes | Group-Object | Sort-Object Name | ForEach-Object { "$($_.Name) x$($_.Count)" }) -join ', ')
}
$cl = @(Read-Lines (Join-Path $Work 'cl.txt') | Where-Object { $_ -match '[0-9]+\.[0-9]+\.[0-9]+' })
$builds = [ordered]@{ cl = $(if ($cl.Count -gt 0) { $cl[0].Trim() } else { 'cl' }); unchanged = [ordered]@{}; partial = @{}; dll = [ordered]@{} }
$st = Read-Status (Join-Path $U 'status.txt')
foreach ($n in $sources) {
    $log = Join-Path $U "$n.log"
    $builds.unchanged[$n] = @{ code = $st[$n]; first = (Get-First $log); warnings = (Get-Warnings $log) }
}
$st = Read-Status (Join-Path $B 'status.txt')
$log = Join-Path $B 'build.log'
$builds.partial = @{ code = $st['partial']; first = (Get-First $log); warnings = (Get-Warnings $log) }
$st = Read-Status (Join-Path $D 'status.txt')
foreach ($m in $models) {
    $log = Join-Path $D "$m.log"
    $builds.dll[$m] = @{ code = $st[$m]; first = (Get-First $log); warnings = (Get-Warnings $log) }
}
if ($progModel) {
    $st = Read-Status (Join-Path $P 'status.txt')
    $builds.program = @{ model = $progModel; code = $st['program']; errors = (Get-Errors (Join-Path $P 'program.log') 3) }
}
$st = Read-Status (Join-Path $Q 'status.txt')
if ($st.ContainsKey('build_cl')) {
    $l = @(Read-Lines (Join-Path $Q 'build_cl.log') | Where-Object { $_.Trim() } | ForEach-Object { $_.Trim() })
    $builds.build_cl = @{ code = $st['build_cl']; lines = @(@($l | Select-Object -First 1) + @($l | Select-Object -Last 2)) }
}
$builds | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $Work 'builds.json') -Encoding utf8

# the comparisons
if ($Python) { $py = @($Python) }
elseif (Get-Command py -ErrorAction SilentlyContinue) { $py = @('py', '-3') }
else { $py = @('python') }
$pyArgs = @($py | Select-Object -Skip 1) + @((Join-Path $T 'tests\windows\windows_check.py'), 'windows', $Ref, $Work)
& $py[0] @pyArgs
exit $LASTEXITCODE
