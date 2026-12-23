param(
  [ValidateSet('Plan','Run','Summarize')][string]$Stage='Plan',
  [ValidateRange(0,100000)][int]$MaxJobs=0
)
$ErrorActionPreference='Stop'
& (Join-Path $PSScriptRoot 'run_sa_sensitivity.ps1') `
  -Stage $Stage `
  -Environments @('CartPole','FetchReachDense','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah') `
  -Relations 'MR1.1,MR1.2,MR1.3,MR2,MR3.1,MR3.2,MR3.3,MR4,MR5' `
  -Runs 1 -Budget 200 -PerOperator 1 -SeedBase 990000 `
  -StudyName 'sa_tcg_sensitivity_expanded_all' -MaxJobs $MaxJobs
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
