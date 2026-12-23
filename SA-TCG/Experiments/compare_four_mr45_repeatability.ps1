param()
$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Workspace=(Split-Path $Root -Parent)
$env:PYTHONPATH=$Root
$Environments=@('FetchReachDense','CartPole','LunarLander','HalfCheetah')

foreach($Environment in $Environments){
  $EnvRoot=Join-Path $Root $Environment
  if($Environment -eq 'FetchReachDense'){
    $Python=Join-Path $Workspace '.venv-fetchreach\Scripts\python.exe'
  }elseif($Environment -eq 'HalfCheetah'){
    $Python=Join-Path $EnvRoot '.venv-gpu\Scripts\python.exe'
  }else{
    $Python=Join-Path $EnvRoot '.venv\Scripts\python.exe'
  }
  $Suffix='budget1000_once_all120_mr45_repeatability'
  $OutputName='output_mr45_repeatability'
  $Random=Join-Path $EnvRoot "global_random_$Suffix\$OutputName"
  $SimpleGA=Join-Path $EnvRoot "simple_ga_$Suffix\$OutputName"
  $SATCG=Join-Path $EnvRoot "sa_tcg_$Suffix\$OutputName"
  $Output=Join-Path $EnvRoot 'search_comparison_mr45_repeatability'
  Write-Host "COMPARE $Environment / MR4,MR5"
  & $Python -m search_baselines.compare_methods `
    --random $Random --simple-ga $SimpleGA --sa-tcg $SATCG `
    --budget 1000 --output $Output
  if($LASTEXITCODE){throw "Comparison failed: $Environment / exit $LASTEXITCODE"}
}
$ReportPython=Join-Path $Root 'CartPole\.venv\Scripts\python.exe'
& $ReportPython -m search_baselines.report_mr45_repeatability_search
if($LASTEXITCODE){throw "MR4/MR5 summary failed: exit $LASTEXITCODE"}
Write-Host 'ALL FOUR MR4/MR5 COMPARISONS COMPLETE'
