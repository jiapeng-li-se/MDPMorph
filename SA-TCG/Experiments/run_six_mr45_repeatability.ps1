param(
  [ValidateSet('Prepare','Audit','Inventory','Run','Summarize')][string]$Stage='Audit',
  [ValidateRange(1,8)][int]$Workers=1,
  [int]$LimitMutants=0,
  [switch]$DryRun
)

$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Python=(Resolve-Path (Join-Path $Root 'CartPole\.venv\Scripts\python.exe')).Path
$env:PYTHONPATH=$Root
$Environments=@('FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking','BipedalWalker')
$Methods=@(
  [pscustomobject]@{Name='SA-TCG';Directory='sa_tcg_budget1000_once_all120_mr45_repeatability'},
  [pscustomobject]@{Name='GlobalRandom';Directory='global_random_budget1000_once_all120_mr45_repeatability'},
  [pscustomobject]@{Name='SimpleGA';Directory='simple_ga_budget1000_once_all120_mr45_repeatability'}
)

if($Stage -eq 'Prepare'){
  if($DryRun){Write-Host 'DRY RUN: prepare isolated six-environment MR4/MR5 repeatability configs.'; return}
  & $Python -m search_baselines.setup_mr45_repeatability_search
  if($LASTEXITCODE -ne 0){throw "Preparation failed (exit $LASTEXITCODE)."}
  Write-Host 'Prepared configs. Existing medium-profile results were not changed.'
  return
}

if($Stage -eq 'Audit'){
  if($DryRun){Write-Host 'DRY RUN: audit 18 isolated outputs, 240 result files expected per method/environment.'; return}
  & $Python -m search_baselines.audit_mr45_repeatability
  if($LASTEXITCODE -ne 0){throw "Audit failed (exit $LASTEXITCODE)."}
  return
}

if($Stage -eq 'Summarize'){
  if($DryRun){Write-Host 'DRY RUN: summarize the validated six-environment MR4/MR5 results.'; return}
  & $Python -m search_baselines.summarize_mr45_repeatability
  if($LASTEXITCODE -ne 0){throw "Summary failed (exit $LASTEXITCODE)."}
  return
}

$Tasks=New-Object System.Collections.ArrayList
foreach($Environment in $Environments){
  foreach($Method in $Methods){
    $Script=Join-Path $Root "$Environment\$($Method.Directory)\run.ps1"
    if(-not (Test-Path -LiteralPath $Script)){
      throw "Missing isolated launcher: $Script. Run -Stage Prepare first."
    }
    [void]$Tasks.Add([pscustomobject]@{
      Environment=$Environment;Method=$Method.Name;Script=$Script
    })
  }
}

if($DryRun){
  Write-Host "DRY RUN: $($Tasks.Count) tasks; each environment has SA-TCG, GlobalRandom and SimpleGA."
  foreach($Task in $Tasks){Write-Host "$($Task.Method) / $($Task.Environment)"}
  return
}

if($Stage -eq 'Inventory'){
  foreach($Task in $Tasks){
    Write-Host "INVENTORY $($Task.Method) / $($Task.Environment)"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Task.Script `
      -Stage Inventory -Workers $Workers -LimitMutants $LimitMutants `
      -Runs 1 -Relations 'MR4,MR5'
    if($LASTEXITCODE -ne 0){throw "Inventory failed: $($Task.Method) / $($Task.Environment), exit $LASTEXITCODE"}
  }
  Write-Host 'All 18 inventories validated.'
  return
}

# Run sequentially, environment first. Each method pipeline uses its own output
# lock and skips result.json files that match the current input hashes. If this
# launcher is interrupted, rerun the same command to continue from valid runs.
foreach($Task in $Tasks){
  Write-Host "RUN $($Task.Method) / $($Task.Environment) / MR4,MR5"
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Task.Script `
    -Stage Run -Workers $Workers -LimitMutants $LimitMutants `
    -Runs 1 -Relations 'MR4,MR5'
  if($LASTEXITCODE -ne 0){
    throw "Search failed: $($Task.Method) / $($Task.Environment), exit $LASTEXITCODE. Rerun this command after resolving the logged error; completed jobs will be skipped."
  }
}
Write-Host 'All 18 MR4/MR5 search pipelines completed.'
Write-Host 'Run -Stage Audit, then -Stage Summarize.'
