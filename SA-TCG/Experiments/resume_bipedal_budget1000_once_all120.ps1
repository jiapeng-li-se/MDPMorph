param(
  [ValidateSet('Audit','Run','Summarize')][string]$Stage='Audit',
  [ValidateRange(1,4)][int]$Workers=1
)

$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Workspace=Split-Path $Root -Parent
$Environment='BipedalWalker'
$Methods=@(
  'sa_tcg_budget1000_once_all120',
  'global_random_budget1000_once_all120',
  'simple_ga_budget1000_once_all120'
)

function Test-LockIsHeld([string]$Path){
  if(-not (Test-Path -LiteralPath $Path)){return $false}
  $Stream=$null
  try {
    $Stream=[System.IO.File]::Open(
      $Path,
      [System.IO.FileMode]::Open,
      [System.IO.FileAccess]::ReadWrite,
      [System.IO.FileShare]::None
    )
    return $false
  } catch [System.IO.IOException] {
    return $true
  } finally {
    if($null -ne $Stream){$Stream.Dispose()}
  }
}

function Assert-NoActiveSearches {
  $LauncherLock=Join-Path $Root '.run_six_budget1000_once_all120.lock'
  if(Test-LockIsHeld $LauncherLock){
    throw "The six-environment scheduler is active. No job was started. Let it finish, then rerun this script. Lock: $LauncherLock"
  }

  # The Python batch runner locks its output with a byte-range lock; use its
  # audit implementation to detect that lock reliably on Windows.
  & (Join-Path $Root 'audit_budget1000_once_all120.ps1') -Environment $Environment
  if($LASTEXITCODE){throw "BipedalWalker pre-run audit failed (exit $LASTEXITCODE). No job was started."}
  $AuditPath=Join-Path $Root 'search_resume_audit_budget1000_once_all120.json'
  $Audit=Get-Content -LiteralPath $AuditPath -Raw | ConvertFrom-Json
  $Held=@($Audit.rows | Where-Object {$_.active_output_lock})
  if($Held.Count -gt 0){
    $Names=($Held | ForEach-Object {$_.method}) -join ', '
    throw "Active BipedalWalker output lock(s) detected for: $Names. No job was started. Let current searches finish, then rerun this script."
  }
}

if($Stage -eq 'Audit'){
  & (Join-Path $Root 'audit_budget1000_once_all120.ps1') -Environment $Environment
  if($LASTEXITCODE){exit $LASTEXITCODE}
  exit 0
}

if($Stage -eq 'Run'){
  Assert-NoActiveSearches
  foreach($Method in $Methods){
    $Launcher=Join-Path $Root "$Environment\$Method\run.ps1"
    Write-Host "RESUME $Environment / $Method (completed result files will be skipped)"
    & $Launcher -Stage Run -Workers $Workers -LimitMutants 0 -Runs 1 -Relations all
    if($LASTEXITCODE){throw "Resume failed for $Method (exit $LASTEXITCODE)"}
  }
  Write-Host 'BipedalWalker resume pipeline finished. Run -Stage Audit to verify completeness.'
  exit 0
}

if($Stage -eq 'Summarize'){
  $Python=Join-Path $Root 'Highway-Parking\.venv\Scripts\python.exe'
  $env:PYTHONPATH=$Root
  & $Python -m search_baselines.summarize_six_env_budget1000_once_all120
  if($LASTEXITCODE){exit $LASTEXITCODE}
  exit 0
}
