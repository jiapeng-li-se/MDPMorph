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
  @('-NoProfile','-ExecutionPolicy','Bypass','-File',$Script,
    '-Stage',$Stage,'-Workers',$Workers,'-LimitMutants',$LimitMutants,
    '-Runs',$Runs,'-Relations',$Relations)
}
if($Sequential){
  foreach($Environment in $Environments){
    $Script=Join-Path $Root "$Environment\simple_ga\run.ps1"
    & powershell @(Arguments-For $Script)
    if($LASTEXITCODE){exit $LASTEXITCODE}
  }
  exit 0
}
$Children=@()
foreach($Environment in $Environments){
  $Script=Join-Path $Root "$Environment\simple_ga\run.ps1"
  $Process=Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden `
    -WorkingDirectory $Workspace -ArgumentList (Arguments-For $Script) -PassThru
  $Children += [pscustomobject]@{Environment=$Environment;Process=$Process}
}
$Failed=@()
foreach($Child in $Children){
  $Child.Process.WaitForExit()
  if($Child.Process.ExitCode -ne 0){$Failed += $Child.Environment}
}
if($Failed.Count){
  Write-Error "SimpleGA stage $Stage failed for: $($Failed -join ', ')"
  exit 1
}
Write-Host "ALL SIX SIMPLEGA BASELINES COMPLETE / $Stage"

