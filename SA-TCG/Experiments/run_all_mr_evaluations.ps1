param(
  [ValidateSet('Inventory','Original','Mutants','Summarize','All')][string]$Stage='All',
  [ValidateRange(1,16)][int]$Workers=1
)
$ErrorActionPreference='Stop'
$Environments=@('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')
foreach($Environment in $Environments){
  Write-Host "=== $Environment / $Stage ==="
  $Script=Join-Path $PSScriptRoot "$Environment\mr_evaluation\run.ps1"
  & powershell -ExecutionPolicy Bypass -File $Script -Stage $Stage -Workers $Workers
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
