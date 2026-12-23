param(
  [ValidateSet('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')]
  [string[]]$Environments=@('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')
)

$ErrorActionPreference='Stop'
$env:PYTHONPATH=$PSScriptRoot
foreach($Environment in $Environments){
  $EnvironmentRoot=Join-Path $PSScriptRoot $Environment
  Write-Host "FREEZE SA-TCG PARAMETERS / $Environment"
  & (Join-Path $EnvironmentRoot ".venv\Scripts\python.exe") -m search_baselines.select_sa_tuning `
    --environment-root $EnvironmentRoot
  if($LASTEXITCODE){throw "Selection failed: $Environment / exit $LASTEXITCODE"}
}
Write-Host 'ALL SA-TCG PARAMETERS FROZEN FROM THRESHOLD-TRAINING DATA'
