param([ValidateSet('Inventory','Original','Mutants','Summarize','All')][string]$Stage='All',[ValidateRange(1,16)][int]$Workers=1,[int]$LimitMutants=0)
$ErrorActionPreference='Stop'
$Python=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..\.venv-fetchreach\Scripts\python.exe')).Path
$Experiments=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Config=Join-Path $PSScriptRoot 'config.json';$env:PYTHONPATH=$Experiments
$Args=@('-m','mdpmorph_evaluation.pipeline','--config',$Config,'--stage',$Stage.ToLower(),'--workers',$Workers)
if($LimitMutants -gt 0){$Args += @('--limit-mutants',$LimitMutants)}
& $Python @Args
exit $LASTEXITCODE
