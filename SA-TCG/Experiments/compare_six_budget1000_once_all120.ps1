param()
$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Workspace=(Split-Path $Root -Parent)
$env:PYTHONPATH=$Root
$Environments=@('FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking','BipedalWalker')

foreach($Environment in $Environments){
  $EnvRoot=Join-Path $Root $Environment
  if($Environment -eq 'FetchReachDense'){
    $Python=Join-Path $Workspace '.venv-fetchreach\Scripts\python.exe'
  }elseif($Environment -eq 'HalfCheetah'){
    $Python=Join-Path $EnvRoot '.venv-gpu\Scripts\python.exe'
  }else{
    $Python=Join-Path $EnvRoot '.venv\Scripts\python.exe'
  }
  $Random=Join-Path $EnvRoot 'global_random_budget1000_once_all120\output_budget1000_once_all120'
  $SimpleGA=Join-Path $EnvRoot 'simple_ga_budget1000_once_all120\output_budget1000_once_all120'
  $SATCG=Join-Path $EnvRoot 'sa_tcg_budget1000_once_all120\output_budget1000_once_all120'
  $Output=Join-Path $EnvRoot 'search_comparison_budget1000_once_all120'
  Write-Host "COMPARE $Environment"
  & $Python -m search_baselines.compare_methods `
    --random $Random --simple-ga $SimpleGA --sa-tcg $SATCG `
    --budget 1000 --output $Output
  if($LASTEXITCODE){throw "Comparison failed: $Environment / exit $LASTEXITCODE"}
}
Write-Host 'ALL SIX COMPARISONS COMPLETE'

