param(
  [ValidateSet('All','FetchReachDense','CartPole','LunarLander','HalfCheetah',
               'Highway-Parking','BipedalWalker')][string]$Environment='All'
)
$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Order=@('FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking','BipedalWalker')
if($Environment -ne 'All'){$Order=@($Environment)}
foreach($Name in $Order){
  if($Name -eq 'FetchReachDense'){
    $Python=Join-Path (Split-Path $Root -Parent) '.venv-fetchreach\Scripts\python.exe'
  }elseif($Name -eq 'HalfCheetah'){
    $Python=Join-Path $Root 'HalfCheetah\.venv-gpu\Scripts\python.exe'
  }else{
    $Python=Join-Path $Root "$Name\.venv\Scripts\python.exe"
  }
  $Python=(Resolve-Path -LiteralPath $Python).Path
  Write-Host "RQ5 MR4/MR5 original-agent calibration: $Name"
  & $Python -u (Join-Path $Root 'search_baselines\prepare_rq5_repeatability.py') --environment $Name
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
Write-Host 'Repeatability calibration and original-agent validation complete.'
