param([string]$Python = 'python', [switch]$SkipRuntimeCheck)
$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $PSScriptRoot 'runtime'
$runtimePython = Join-Path $runtime 'Scripts\python.exe'
function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $Arguments" }
}
Invoke-Checked $Python @('-c', "import sys,struct; assert sys.version_info[:2]==(3,10) and struct.calcsize('P')==8, 'Install 64-bit Python 3.10 first'")
if (-not (Test-Path -LiteralPath $runtimePython)) {
    if (Test-Path -LiteralPath $runtime) { throw "Runtime directory exists but is incomplete: $runtime. Choose another package copy or repair it manually." }
    Invoke-Checked $Python @('-m','venv',$runtime)
}
Invoke-Checked $runtimePython @('-m','pip','install','--index-url','https://pypi.org/simple','-r',(Join-Path $PSScriptRoot 'requirements-build.txt'))
Invoke-Checked $runtimePython @('-m','pip','install','-r',(Join-Path $PSScriptRoot 'requirements-torch.txt'))
Invoke-Checked $runtimePython @('-m','pip','install','--index-url','https://pypi.org/simple','--find-links',(Join-Path $PSScriptRoot 'wheels'),'--only-binary=:all:','-r',(Join-Path $PSScriptRoot 'requirements-runtime.txt'))
Invoke-Checked $runtimePython @('-m','pip','install','--no-deps',(Join-Path $PSScriptRoot 'wheels\pytorch3d-0.7.8-cp310-cp310-win_amd64.whl'))
Invoke-Checked $runtimePython @('-m','pip','check')
if (-not $SkipRuntimeCheck) {
    Invoke-Checked $runtimePython @('-B',(Join-Path $PSScriptRoot 'check_runtime.py'))
}
Write-Host 'Installation complete. See START_HERE.md before running a reconstruction.'
