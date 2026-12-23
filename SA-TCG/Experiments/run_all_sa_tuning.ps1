param(
  [ValidateSet('Inventory','Run','Summarize')][string]$Stage='Run',
  [ValidateSet('exploit','balanced','explore')]
  [string[]]$Profiles=@('exploit','balanced','explore'),
  [ValidateSet('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')]
  [string[]]$Environments=@('FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking','BipedalWalker'),
  [ValidateRange(1,4)][int]$Workers=1,
  [int]$LimitMutants=0,
  [int]$Runs=0,
  [string]$Relations='all'
)

$ErrorActionPreference='Stop'
foreach($Environment in $Environments){
  $Launcher=Join-Path $PSScriptRoot "$Environment\sa_tcg_tuning\run.ps1"
  if(-not (Test-Path -LiteralPath $Launcher)){throw "Missing $Launcher"}
  foreach($Profile in $Profiles){
    Write-Host "SA-TCG TUNING / $Environment / $Profile / $Stage"
    & $Launcher -Stage $Stage -Profile $Profile -Workers $Workers `
      -LimitMutants $LimitMutants -Runs $Runs -Relations $Relations
    if($LASTEXITCODE){throw "Failed: $Environment / $Profile / exit $LASTEXITCODE"}
  }
}
Write-Host 'ALL REQUESTED SA-TCG TUNING TASKS COMPLETE'
