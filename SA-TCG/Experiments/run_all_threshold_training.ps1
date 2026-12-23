param([ValidateSet('Original','Fit','All')][string]$Stage='All')
$ErrorActionPreference='Stop'
$environments=@('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')
foreach($environment in $environments) {
  Write-Host "=== $environment / $Stage ==="
  $script=Join-Path $PSScriptRoot "$environment\threshold_training\run.ps1"
  & powershell -ExecutionPolicy Bypass -File $script -Stage $Stage
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
