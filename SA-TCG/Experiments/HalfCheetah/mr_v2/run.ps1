param(
  [ValidateSet('CandidateCases','SelectCases','CornerCases','Cases','ThresholdData','Fit','MR3Eligibility','Inventory','Original','ValidateOriginal','Mutants','RuntimeFaults','Summarize','All')][string]$Stage='Cases',
  [ValidateSet('Small','Medium','Large','Compliant','CompliantMR3','Stochastic','StochasticMR3','Repeatability','Corner','FixedMR345')][string]$Profile='Medium',
  [ValidateRange(1,16)][int]$Workers=1,
  [int]$LimitMutants=0,
  [switch]$AllowFailedOriginalGate
)
$ErrorActionPreference='Stop'
$Python=(Resolve-Path (Join-Path $PSScriptRoot '..\.venv-gpu\Scripts\python.exe')).Path
$Experiments=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$env:PYTHONPATH=$Experiments
$ProfileName=$Profile.ToLowerInvariant()
$ProfileRoot=Join-Path $PSScriptRoot (Join-Path 'profiles' $ProfileName)
$MrConfig=Join-Path $PSScriptRoot ('mr_config_' + $ProfileName + '.json')
$FitConfig=Join-Path $ProfileRoot 'fit_config.json'
$EvalConfig=Join-Path $ProfileRoot 'evaluation_config.json'
$OriginalModel=(Get-Content -LiteralPath $EvalConfig -Raw | ConvertFrom-Json).original_model
$OriginalModel=(Resolve-Path (Join-Path $ProfileRoot $OriginalModel)).Path
function Run-CandidateCases {
  $Candidate=Join-Path $PSScriptRoot 'candidate_cases\source_test_cases.npz'
  if(Test-Path $Candidate){Write-Host "SKIP existing candidate archive $Candidate";return}
  & $Python (Join-Path $Experiments 'generate_mr_test_cases.py') --config (Join-Path $PSScriptRoot 'candidate_cases\config.json')
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
function Run-SelectCases {
  $Selected=Join-Path $PSScriptRoot 'cases\source_test_cases.npz'
  if(Test-Path $Selected){Write-Host "SKIP existing selected archive $Selected";return}
  & $Python -m mdpmorph_v2.select_policy_sensitive_cases --config (Join-Path $PSScriptRoot 'case_selection.json')
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
function Run-CornerCases {
  $Selected=Join-Path $PSScriptRoot 'cases_corner\source_test_cases.npz'
  if(Test-Path $Selected){Write-Host "SKIP existing corner archive $Selected";return}
  & $Python -m mdpmorph_v2.select_policy_sensitive_cases --config (Join-Path $PSScriptRoot 'corner_case_selection.json')
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
function Run-ThresholdData {
  $Output=Join-Path $ProfileRoot 'threshold_data\original'
  if(Test-Path (Join-Path $Output 'manifest.json')){Write-Host "SKIP existing threshold data $Output";return}
  $FitSettings=Get-Content -LiteralPath $FitConfig -Raw | ConvertFrom-Json
  $Relations=if($Profile -in @('CompliantMR3','StochasticMR3')){
    'MR3.1,MR3.2,MR3.3'
  }elseif($FitSettings.relations_argument){
    $FitSettings.relations_argument
  }else{
    'all'
  }
  & $Python -m mdpmorph_v2.raw_runner --config $MrConfig --model $OriginalModel --policy-kind sb3 --relations $Relations --split threshold_train --output $Output
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
function Run-Fit {
  $Rules=Join-Path $ProfileRoot 'rules\suite_rules.json'
  if(Test-Path $Rules){Write-Host "SKIP existing suite rules $Rules";return}
  & $Python -m mdpmorph_v2.fit_suite_rules --config $FitConfig
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
function Run-MR3Eligibility {
  $EligibilityRoot=Join-Path $ProfileRoot 'mr3_eligibility'
  New-Item -ItemType Directory -Path $EligibilityRoot -Force | Out-Null
  $Eligibility=Join-Path $EligibilityRoot 'eligible_cases.json'
  if(Test-Path $Eligibility){Write-Host "SKIP existing MR3 eligibility $Eligibility";return}
  $Raw=Join-Path $EligibilityRoot 'original_evaluation'
  if(-not (Test-Path (Join-Path $Raw 'manifest.json'))){
    if(Test-Path $Raw){
      $Stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
      Move-Item -LiteralPath $Raw -Destination ($Raw + '.incomplete_' + $Stamp)
    }
    $Log=Join-Path $EligibilityRoot 'original_evaluation.log'
    # Keep native stderr separate. Windows PowerShell 5.1 otherwise converts a
    # harmless Python warning into a NativeCommandError before Tee-Object sees it.
    $StdErrLog=$Log + '.stderr.log'
    $RunnerArgs=@('-u','-m','mdpmorph_v2.raw_runner','--config',$MrConfig,
      '--model',$OriginalModel,'--policy-kind','sb3','--relations','MR3.1,MR3.2,MR3.3',
      '--split','evaluation','--output',$Raw)
    $RunnerProcess=Start-Process -FilePath $Python -ArgumentList $RunnerArgs `
      -WindowStyle Hidden -PassThru -RedirectStandardOutput $Log -RedirectStandardError $StdErrLog
    $ShownLines=0
    while(-not $RunnerProcess.HasExited){
      Start-Sleep -Seconds 5
      if(Test-Path $Log){
        $CurrentLines=@(Get-Content -LiteralPath $Log)
        if($CurrentLines.Count -gt $ShownLines){
          $CurrentLines[$ShownLines..($CurrentLines.Count-1)] | ForEach-Object {Write-Host $_}
          $ShownLines=$CurrentLines.Count
        }
      }
      $RunnerProcess.Refresh()
    }
    $RunnerProcess.WaitForExit()
    if(Test-Path $Log){
      $CurrentLines=@(Get-Content -LiteralPath $Log)
      if($CurrentLines.Count -gt $ShownLines){
        $CurrentLines[$ShownLines..($CurrentLines.Count-1)] | ForEach-Object {Write-Host $_}
      }
    }
    if((Test-Path $StdErrLog) -and (Get-Item -LiteralPath $StdErrLog).Length -gt 0){
      $NativeMessages=Get-Content -LiteralPath $StdErrLog -Raw
      Add-Content -LiteralPath $Log -Value ("`r`n[stderr messages]`r`n" + $NativeMessages)
      Write-Host $NativeMessages -ForegroundColor DarkYellow
    }
    if($RunnerProcess.ExitCode){exit $RunnerProcess.ExitCode}
  }
  & $Python -m mdpmorph_v2.build_mr3_eligibility --raw-output $Raw --output $Eligibility
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
function Run-Evaluation([string]$Name) {
  $Args=@('-m','mdpmorph_v2.pipeline','--config',$EvalConfig,'--stage',$Name.ToLowerInvariant(),'--workers',$Workers)
  if($LimitMutants -gt 0){$Args += @('--limit-mutants',$LimitMutants)}
  if($AllowFailedOriginalGate){$Args += '--allow-failed-original-gate'}
  & $Python @Args
  if($LASTEXITCODE){exit $LASTEXITCODE}
}

switch($Stage){
  'CandidateCases' {Run-CandidateCases}
  'SelectCases' {Run-CandidateCases;Run-SelectCases}
  'CornerCases' {Run-CandidateCases;Run-CornerCases}
  'Cases' {Run-CandidateCases;if($ProfileName -eq 'corner'){Run-CornerCases}else{Run-SelectCases}}
  'ThresholdData' {Run-ThresholdData}
  'Fit' {Run-Fit}
  'MR3Eligibility' {Run-MR3Eligibility}
  'Inventory' {Run-Evaluation 'inventory'}
  'Original' {Run-Evaluation 'original'}
  'ValidateOriginal' {Run-Evaluation 'original_report'}
  'Mutants' {Run-Evaluation 'mutants'}
  'RuntimeFaults' {Run-Evaluation 'runtime_faults'}
  'Summarize' {Run-Evaluation 'summarize'}
  'All' {Run-CandidateCases;if($ProfileName -eq 'corner'){Run-CornerCases}else{Run-SelectCases};Run-ThresholdData;Run-Fit;if($ProfileName -in @('corner','fixedmr345')){Run-MR3Eligibility};Run-Evaluation 'inventory';Run-Evaluation 'original';Run-Evaluation 'original_report';Run-Evaluation 'mutants';Run-Evaluation 'runtime_faults';Run-Evaluation 'summarize'}
}













