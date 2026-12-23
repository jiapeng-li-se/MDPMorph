param(
  [ValidateSet('Inventory','Run','Summarize')][string]$Stage,
  [ValidateRange(1,4)][int]$Workers=1,
  [int]$LimitMutants=0,
  [int]$Runs=0,
  [string]$Relations='all',
  [switch]$Sequential
)
$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Workspace=(Split-Path $Root -Parent)
$Environments=@('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')

function Arguments-For([string]$Script){
  return @('-NoProfile','-ExecutionPolicy','Bypass','-File',$Script,
    '-Stage',$Stage,'-Workers',$Workers,'-LimitMutants',$LimitMutants,
    '-Runs',$Runs,'-Relations',$Relations)
}

if($Sequential){
  foreach($Environment in $Environments){
    $Script=Join-Path $Root "$Environment\sa_tcg\run.ps1"
    Write-Host "===== SA-TCG $Environment / $Stage / sequential ====="
    & powershell @(Arguments-For $Script)
    if($LASTEXITCODE){exit $LASTEXITCODE}
  }
  exit 0
}

if($Workers -gt 1){
  Write-Warning 'Six environments run concurrently; Workers=1 is recommended.'
}
$Children=@()
foreach($Environment in $Environments){
  $Script=Join-Path $Root "$Environment\sa_tcg\run.ps1"
  Write-Host "LAUNCH SA-TCG $Environment / $Stage"
  $Process=Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden `
    -WorkingDirectory $Workspace -ArgumentList (Arguments-For $Script) -PassThru
  $Children += [pscustomobject]@{Environment=$Environment;Process=$Process}
}
$Failed=@()
foreach($Child in $Children){
  $Child.Process.WaitForExit()
  if($Child.Process.ExitCode -eq 0){
    Write-Host "COMPLETE SA-TCG $($Child.Environment) / $Stage"
  }else{
    Write-Error "FAILED SA-TCG $($Child.Environment) / $Stage / exit code $($Child.Process.ExitCode)" -ErrorAction Continue
    $Failed += $Child.Environment
  }
}
if($Failed.Count){
  Write-Error "SA-TCG stage $Stage failed for: $($Failed -join ', ')"
  exit 1
}
Write-Host "ALL SIX SA-TCG EXPERIMENTS COMPLETE / $Stage"

