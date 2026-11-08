param(
    [string]$Python = '',
    [ValidateSet('check','tests','calibrate','reconstruct','view')][string]$Task = 'check',
    [string]$InputDir = 'datasets\MarkA4photos\marka4-1',
    [string]$OutputDir = '',
    [string]$Model = '',
    [switch]$CaptureConfirmed
)
$ErrorActionPreference = 'Stop'
$projectRoot = Join-Path (Split-Path -Parent $PSScriptRoot) 'project'
if (-not $Python) { $Python = Join-Path $PSScriptRoot 'runtime\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python)) { throw "Python is missing. Run environment\Install-Windows.ps1 first, or provide -Python." }
$env:TORCH_HOME = Join-Path $projectRoot 'pretrained\torch'
$env:PYTHONDONTWRITEBYTECODE = '1'
Push-Location $projectRoot
try {
    if (-not [IO.Path]::IsPathRooted($InputDir)) { $InputDir = Join-Path $projectRoot $InputDir }
    if (-not $OutputDir) { $OutputDir = Join-Path $projectRoot ('outputs\' + $Task + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')) }
    $commandArgs = switch ($Task) {
        'check' { @('-B',(Join-Path $PSScriptRoot 'check_runtime.py')) }
        'tests' { @('-B','-m','pytest','-q','-p','no:cacheprovider','tests','--basetemp',$OutputDir) }
        'calibrate' { @('-B','scripts\calibrate_marked_a4.py','--input-dir',$InputDir,'--output-dir',$OutputDir) }
        'reconstruct' {
            if (-not $CaptureConfirmed) { throw 'Confirm the actual same phone/lens/zoom/framing capture conditions, then pass -CaptureConfirmed. Do not use this switch for heterogeneous captures.' }
            @('-B','scripts\run_marked_a4_length_repair.py','--input-dir',$InputDir,'--output-dir',$OutputDir,'--capture-confirmed')
        }
        'view' {
            if (-not $Model) { throw '-Model must point to an existing OBJ, PLY, STL or GLB.' }
            @('-B','scripts\view_3d_model.py',$Model)
        }
    }
    & $Python @commandArgs
    if ($LASTEXITCODE -ne 0) { throw "Project command failed ($LASTEXITCODE). Inspect the stage log in $OutputDir." }
} finally { Pop-Location }
