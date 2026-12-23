param(
  [ValidateRange(1,4)][int]$BaselineMaxConcurrent=4,
  [ValidateRange(1,4)][int]$Workers=1,
  [string]$Relations='all'
)

$ErrorActionPreference='Stop'
$Five=@(
  'FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking'
)

Write-Host 'PHASE 1/4: complete Random and SimpleGA on the first five environments'
& (Join-Path $PSScriptRoot 'run_all_search_methods.ps1') `
  -Stage Run `
  -Algorithms @('Random','SimpleGA') `
  -Environments $Five `
  -MaxConcurrent $BaselineMaxConcurrent `
  -Workers $Workers `
  -Relations $Relations
if($LASTEXITCODE){
  throw "Five-environment baseline phase failed with exit $LASTEXITCODE"
}

Write-Host 'PHASE 2/4: start leakage-safe SA-TCG tuning on the same five environments'
& (Join-Path $PSScriptRoot 'run_all_sa_tuning.ps1') `
  -Stage Run `
  -Environments $Five `
  -Workers $Workers `
  -Relations $Relations
if($LASTEXITCODE){
  throw "Five-environment SA-TCG tuning phase failed with exit $LASTEXITCODE"
}

Write-Host 'PHASE 3/4: freeze per-MR parameters from threshold-training results'
& (Join-Path $PSScriptRoot 'select_all_sa_tuning.ps1') -Environments $Five
if($LASTEXITCODE){
  throw "Five-environment SA-TCG parameter selection failed with exit $LASTEXITCODE"
}

Write-Host 'PHASE 4/4: evaluate SA-TCG-Tuned on held-out mutants'
& (Join-Path $PSScriptRoot 'run_all_search_methods.ps1') `
  -Stage Run `
  -Algorithms @('SA-TCG-Tuned') `
  -Environments $Five `
  -MaxConcurrent 3 `
  -Workers $Workers `
  -Relations $Relations
if($LASTEXITCODE){
  throw "Five-environment SA-TCG-Tuned evaluation failed with exit $LASTEXITCODE"
}

Write-Host 'FIRST FIVE BASELINES, TUNING, AND HELD-OUT SA-TCG EVALUATION COMPLETE'
