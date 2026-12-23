param(
  [ValidateSet('Inventory','Run','Summarize')][string]$Stage,
  [ValidateSet('exploit','balanced','explore')][string]$Profile='balanced',
  [ValidateRange(1,8)][int]$Workers=1,
  [int]$LimitMutants=0,
  [int]$Runs=0,
  [string]$Relations='all'
)
$ErrorActionPreference='Stop'
$Python=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..\.venv-fetchreach\Scripts\python.exe')).Path
$Experiments=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$env:PYTHONPATH=$Experiments
$Config=Join-Path $PSScriptRoot ("config_{0}.json" -f $Profile)
$Arguments=@('-m','search_baselines.batch_pipeline','--config',$Config,
  '--stage',$Stage.ToLowerInvariant(),'--workers',$Workers,'--relations',$Relations)
if($LimitMutants -gt 0){$Arguments += @('--limit-mutants',$LimitMutants)}
if($Runs -gt 0){$Arguments += @('--runs',$Runs)}
& $Python @Arguments
if($LASTEXITCODE){exit $LASTEXITCODE}
