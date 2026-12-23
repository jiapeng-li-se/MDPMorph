param(
  [ValidateSet('Plan','Run','Summarize')][string]$Stage='Plan',
  [string[]]$Environments=@('CartPole','FetchReachDense'),
  [string]$Relations='MR1.2,MR3.2',
  [ValidateRange(1,10)][int]$Runs=2,
  [ValidateRange(1,100000)][int]$Budget=200,
  [ValidateRange(1,10)][int]$PerOperator=1,
  [ValidateRange(0,100000)][int]$MaxJobs=0,
  [int]$SeedBase=970000,
  [string]$StudyName='sa_tcg_sensitivity'
)
$ErrorActionPreference='Stop'
$ExperimentRoot=$PSScriptRoot
$env:PYTHONPATH=$ExperimentRoot
$allowed=@('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')
foreach($name in $Environments) {
  if($name -notin $allowed) { throw "Unknown environment: $name" }
  $envRoot=Join-Path $ExperimentRoot $name
  if($name -eq 'FetchReachDense') {
    $python=Join-Path $ExperimentRoot '..\.venv-fetchreach\Scripts\python.exe'
  } elseif($name -eq 'HalfCheetah') {
    $python=Join-Path $envRoot '.venv-gpu\Scripts\python.exe'
  } else {
    $python=Join-Path $envRoot '.venv\Scripts\python.exe'
  }
  if(-not (Test-Path -LiteralPath $python)) { throw "Python not found: $python" }
  Write-Host "$Stage / $name"
  if($Stage -eq 'Run') {
    $entry=@('-m','search_baselines.sa_sensitivity')
  } else {
    # Plan and summary need only the standard library; avoid slow ML imports.
    $entry=@('-S',(Join-Path $ExperimentRoot 'search_baselines\sa_sensitivity.py'))
  }
  $argv=$entry+@('--environment-root',$envRoot,'--stage',$Stage.ToLowerInvariant(),
    '--relations',$Relations,'--runs',$Runs,'--budget',$Budget,
    '--per-operator',$PerOperator,'--seed-base',$SeedBase,
    '--max-jobs',$MaxJobs,'--study-name',$StudyName)
  & $python @argv
  if($LASTEXITCODE -ne 0) { throw "$Stage failed for $name (exit $LASTEXITCODE)" }
}
