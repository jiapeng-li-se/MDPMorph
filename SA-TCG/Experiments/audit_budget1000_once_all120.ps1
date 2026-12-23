param(
  [ValidateSet('FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking','BipedalWalker')]
  [string]$Environment,
  [ValidateSet('sa_tcg_budget1000_once_all120','global_random_budget1000_once_all120','simple_ga_budget1000_once_all120')]
  [string]$MethodDirectory,
  [int]$LimitMutants=0,
  [string]$Relation
)

$ErrorActionPreference='Stop'
$Experiments=$PSScriptRoot
$Python=(Resolve-Path (Join-Path $Experiments 'Highway-Parking\.venv\Scripts\python.exe')).Path
$env:PYTHONPATH=$Experiments
$Arguments=@('-m','search_baselines.validate_budget1000_resume')
if($Environment){$Arguments += @('--environment',$Environment)}
if($MethodDirectory){$Arguments += @('--method-directory',$MethodDirectory)}
if($LimitMutants -gt 0){$Arguments += @('--limit-mutants',$LimitMutants)}
if($Relation){$Arguments += @('--relation',$Relation)}
& $Python @Arguments
if($LASTEXITCODE){exit $LASTEXITCODE}
