param([ValidateSet('Original','Fit','All')][string]$Stage='All')
$ErrorActionPreference='Stop'
$Python=(Resolve-Path (Join-Path $PSScriptRoot '..\..\..\.venv-fetchreach\Scripts\python.exe')).Path
$Experiments=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Config=Join-Path $PSScriptRoot 'config.json'; $env:PYTHONPATH=$Experiments
if($Stage -in @('Original','All')) { & $Python -m mdpmorph_thresholds.collect --config $Config; if($LASTEXITCODE){exit $LASTEXITCODE} }
if($Stage -in @('Fit','All')) { & $Python -m mdpmorph_thresholds.fit --config $Config; exit $LASTEXITCODE }
