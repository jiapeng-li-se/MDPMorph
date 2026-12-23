param(
  [ValidateSet('Check','Prepare','Run','Audit','Summarize')][string]$Stage='Check',
  [ValidateRange(1,4)][int]$Workers=1,
  [int]$LimitMutants=0,
  [ValidateRange(1,3)][int]$MaxConcurrentEnvironments=2,
  [ValidateSet('All','FetchReachDense','CartPole','LunarLander','HalfCheetah',
               'Highway-Parking','BipedalWalker')][string]$Environment='All',
  [switch]$DryRun,
  [switch]$SkipSummary
)
$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$RequestedEnvironment=$Environment
$Environments=@('FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking','BipedalWalker')
if($Environment -ne 'All'){$Environments=@($Environment)}
$ShortRelations='MR1.1,MR1.2,MR1.3,MR2,MR3.1,MR3.2,MR3.3'
if($Stage -eq 'Run' -and $Environment -eq 'All' -and
   ($Workers * $MaxConcurrentEnvironments) -gt 4){
  throw 'Workers times MaxConcurrentEnvironments must be at most 4 to avoid the earlier MuJoCo/page-file allocation failures.'
}
if($DryRun){
  Write-Host "RQ5 DRY RUN: environments=$($Environments -join ', '); maximum concurrent environments=$MaxConcurrentEnvironments; workers per environment=$Workers"
  return
}
function Get-RepeatabilityRules([string]$Name){
  $Profile=Join-Path $Root "$Name\mr_v2\profiles\repeatability"
  if($Name -eq 'CartPole'){
    return Join-Path $Profile 'rules_search_mr45\suite_rules.json'
  }
  return Join-Path $Profile 'rules\suite_rules.json'
}

function Ensure-RepeatabilityCalibration([string]$Name,[bool]$PrepareMissing){
  $Profile=Join-Path $Root "$Name\mr_v2\profiles\repeatability"
  $RepeatConfig=Join-Path $Root "$Name\mr_v2\mr_config_repeatability.json"
  $Rules=Get-RepeatabilityRules $Name
  $Validation=Join-Path $Profile 'output\original_validation\original_validation.json'
  if(-not (Test-Path -LiteralPath $RepeatConfig)){
    throw "$Name MR4/MR5 repeatability configuration is missing: $RepeatConfig"
  }
  $Settings=Get-Content -LiteralPath $RepeatConfig -Raw | ConvertFrom-Json
  if($Settings.repeatability.identity_noise_mode -ne 'independent_transition_streams' -or
     -not $Settings.assumption_compliance.transition_noise.enabled){
    throw "$Name MR4/MR5 is still deterministic or shares one noise stream."
  }
  $NeedsPrepare=(-not (Test-Path -LiteralPath $Rules) -or
                 -not (Test-Path -LiteralPath $Validation))
  if($NeedsPrepare -and $PrepareMissing){
    Write-Host "PREPARE ${Name}: collecting/fitting original-agent MR4/MR5 calibration only where missing"
    & (Join-Path $Root 'prepare_rq5_repeatability.ps1') -Environment $Name
    if($LASTEXITCODE){throw "$Name repeatability preparation failed (exit $LASTEXITCODE). See $Profile\preparation_logs."}
  }
  if(-not (Test-Path -LiteralPath $Rules) -or
     -not (Test-Path -LiteralPath $Validation)){
    Write-Warning "$Name MR4/MR5 calibration is incomplete. Run -Stage Prepare or -Stage Run to prepare missing original-agent artifacts."
    return $false
  }
  $Report=Get-Content -LiteralPath $Rules -Raw | ConvertFrom-Json
  foreach($Relation in @('MR4','MR5')){
    if(-not $Report.rules.$Relation.active){
      throw "$Name $Relation is inactive in the fitted rules: $Rules"
    }
  }
  $ValidationReport=Get-Content -LiteralPath $Validation -Raw | ConvertFrom-Json
  if($ValidationReport.uses_mutants -ne $false){
    throw "$Name MR4/MR5 original-agent validation must use only the original agent: $Validation"
  }
  Write-Host "READY ${Name}: MR4/MR5 repeatability thresholds and original-agent validation are present"
  return $true
}

if($Stage -in @('Check','Prepare','Run') -and
   -not ($Stage -eq 'Run' -and $RequestedEnvironment -eq 'All' -and
         $MaxConcurrentEnvironments -gt 1)){
foreach($Environment in $Environments){
  $PrepareMissing=($Stage -in @('Prepare','Run'))
  $Ready=Ensure-RepeatabilityCalibration $Environment $PrepareMissing
  if($Environment -eq 'CartPole'){
    Write-Warning 'CartPole MR5 uses the original-only internal validation split; no new external original-agent validation is run.'
  }
  if($Environment -eq 'HalfCheetah'){
    Write-Warning 'HalfCheetah MR5 previously had 1/10 false-positive original-agent suites; report this limitation.'
  }
  if($Ready){Write-Host "READY ${Environment}: repeatability rules verified"}
}
}
if($Stage -eq 'Check'){return}
if($Stage -eq 'Prepare'){Write-Host 'Repeatability preparation stage finished.'; return}
$Python=(Resolve-Path (Join-Path $Root 'CartPole\.venv\Scripts\python.exe')).Path
$env:PYTHONPATH=$Root
function Invoke-Rq5Report([bool]$RequireComplete){
  $Prefix=if($RequireComplete){'final'}else{'audit'}
  $ReportPath=Join-Path $Root ("rq5_ablation_results\{0}_{1}" -f $Prefix,(Get-Date -Format 'yyyyMMdd_HHmmss'))
  $Args=@('-m','search_baselines.report_rq5_ablation','--output-dir',$ReportPath)
  if($RequireComplete){$Args += '--require-complete'}
  & $Python @Args
  if($LASTEXITCODE){exit $LASTEXITCODE}
}
if($Stage -eq 'Audit'){
  Invoke-Rq5Report $false
  return
}
if($Stage -eq 'Summarize'){
  Invoke-Rq5Report $true
  return
}
if($RequestedEnvironment -eq 'All'){
  $LockPath=Join-Path $Root '.run_rq5_ablation.lock'
  $StatePath=Join-Path $Root '.run_rq5_ablation.state.json'
  $Lock=$null
  try {
    $Lock=[System.IO.File]::Open($LockPath,
      [System.IO.FileMode]::OpenOrCreate,[System.IO.FileAccess]::ReadWrite,
      [System.IO.FileShare]::None)
  } catch [System.IO.IOException] {
    $LatestLog=Get-ChildItem -LiteralPath (Join-Path $Root 'rq5_run_logs') -Directory -ErrorAction SilentlyContinue |
      Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $LogHint=if($null -ne $LatestLog){$LatestLog.FullName}else{'no scheduler log directory found'}
    throw "The RQ5 scheduler lock is held by another process. Do not delete the lock or start a duplicate run. Check state $StatePath and latest logs ($LogHint); wait for the existing run, or stop it from its original PowerShell window before retrying."
  }
  $OwnsState=$false
  $Active=New-Object System.Collections.ArrayList
  function Save-Active {
    $Rows=New-Object System.Collections.ArrayList
    foreach($Item in $Active){
      if($null -eq $Item -or $null -eq $Item.Process){continue}
      $ChildProcess=$Item.Process
      try {
        $ChildProcess.Refresh()
        if($ChildProcess.HasExited){continue}
        $ChildPid=[int]$ChildProcess.Id
      } catch {continue}
      $StartText=$null
      try {
        $ProcessStart=$ChildProcess.StartTime
        if($null -ne $ProcessStart){
          $StartText=$ProcessStart.ToUniversalTime().ToString('o')
        }
      } catch {}
      if([string]::IsNullOrWhiteSpace([string]$StartText)){
        try {
          $ProcessInfo=Get-Process -Id $ChildPid -ErrorAction Stop
          $StartText=$ProcessInfo.StartTime.ToUniversalTime().ToString('o')
        } catch {}
      }
      [void]$Rows.Add([pscustomobject]@{
        ProcessId=$ChildPid; StartTime=$StartText; Environment=$Item.Environment
      })
    }
    if($Rows.Count -eq 0){
      Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue
      return
    }
    $Rows | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath "$StatePath.tmp" -Encoding UTF8
    Move-Item -LiteralPath "$StatePath.tmp" -Destination $StatePath -Force
  }
  try {
    # Do not kill processes from a stale state file. If a child is still alive,
    # refuse to start another scheduler and let its output lock protect results.
    if(Test-Path -LiteralPath $StatePath){
      try {
        $ParsedState=Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json
        # ConvertFrom-Json returns different shapes for a single record,
        # multiple records, and older nested-array state files. Normalize them
        # before reading PID fields so an array is never cast directly to int.
        $Old=New-Object System.Collections.ArrayList
        $StateQueue=New-Object System.Collections.Queue
        $StateQueue.Enqueue($ParsedState)
        while($StateQueue.Count -gt 0){
          $Candidate=$StateQueue.Dequeue()
          if($null -eq $Candidate){continue}
          if($Candidate -is [System.Array]){
            foreach($Nested in $Candidate){$StateQueue.Enqueue($Nested)}
          }else{
            [void]$Old.Add($Candidate)
          }
        }
      }
      catch {throw "Cannot parse scheduler state at $StatePath. No jobs were launched; preserve and inspect this file. $($_.Exception.Message)"}
      if($Old.Count -eq 0){
        throw "Scheduler state at $StatePath contains no child records. No jobs were launched; preserve and inspect this file."
      }
      $LiveChildren=New-Object System.Collections.ArrayList
      foreach($Entry in $Old){
        $PidValues=@($Entry.ProcessId)
        $StartValues=@($Entry.StartTime)
        if($PidValues.Count -eq 0){
          throw "Scheduler state at $StatePath has a record without PID data. No jobs were launched."
        }
        for($Index=0;$Index -lt $PidValues.Count;$Index++){
          $ChildPid=0
          if(-not [int]::TryParse([string]$PidValues[$Index],[ref]$ChildPid)){
            throw "Scheduler state at $StatePath contains a non-integer PID. No jobs were launched."
          }
          $Found=Get-Process -Id $ChildPid -ErrorAction SilentlyContinue
          if($null -eq $Found){continue}
          $StartValue=if($StartValues.Count -gt $Index){$StartValues[$Index]}elseif($StartValues.Count -gt 0){$StartValues[0]}else{$null}
          if($null -eq $StartValue -or [string]::IsNullOrWhiteSpace([string]$StartValue)){
            [void]$LiveChildren.Add("$($Entry.Environment): PID $($Found.Id) (start time unavailable)")
            continue
          }
          try {
            if($null -eq $StartValue){continue}
            $Expected=[datetime]::Parse([string]$StartValue).ToUniversalTime()
            if([math]::Abs(($Found.StartTime.ToUniversalTime()-$Expected).TotalSeconds) -le 2){
              [void]$LiveChildren.Add("$($Entry.Environment): PID $($Found.Id)")
            }
          } catch {}
        }
      }
      if($LiveChildren.Count -gt 0){
        throw "Previous RQ5 child process(es) are still active: $($LiveChildren -join ', '). No new jobs were launched."
      }
      Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue
    }
    $OwnsState=$true
    $LogRoot=Join-Path $Root ("rq5_run_logs\"+(Get-Date -Format 'yyyyMMdd_HHmmss'))
    New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null
    $Pending=New-Object System.Collections.Queue
    foreach($Name in $Environments){$Pending.Enqueue($Name)}
    $Failures=New-Object System.Collections.ArrayList
    $Completed=0
    while($Pending.Count -gt 0 -or $Active.Count -gt 0){
      while($Pending.Count -gt 0 -and $Active.Count -lt $MaxConcurrentEnvironments){
        $Name=[string]$Pending.Dequeue()
        $Out=Join-Path $LogRoot "$Name.out.log"
        $Err=Join-Path $LogRoot "$Name.err.log"
        $SafeScript=$PSCommandPath.Replace("'","''")
        $SafeName=$Name.Replace("'","''")
        # Preserve failures instead of unconditionally converting every child
        # result to exit 0. The child does not summarize; the parent does so once.
        $Command="`$ErrorActionPreference='Stop'; try { & '$SafeScript' -Stage Run -Environment '$SafeName' -Workers $Workers -LimitMutants $LimitMutants -MaxConcurrentEnvironments 1 -SkipSummary; if (-not `$?) { exit 1 }; if (`$null -ne `$LASTEXITCODE -and `$LASTEXITCODE -ne 0) { exit `$LASTEXITCODE }; exit 0 } catch { [Console]::Error.WriteLine((`$_ | Out-String)); exit 1 }"
        $Encoded=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Command))
        Write-Host "LAUNCH RQ5 / $Name"
        $Process=Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden `
          -WorkingDirectory (Split-Path $Root -Parent) `
          -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand',$Encoded) `
          -RedirectStandardOutput $Out -RedirectStandardError $Err -PassThru
        if($null -eq $Process){throw "Failed to launch child scheduler for $Name."}
        [void]$Active.Add([pscustomobject]@{Environment=$Name;Process=$Process;Err=$Err})
        Save-Active
      }
      foreach($Item in @($Active)){
        $Item.Process.Refresh()
        if(-not $Item.Process.HasExited){continue}
        $Item.Process.WaitForExit()
        $Completed++
        if($Item.Process.ExitCode -eq 0){
          Write-Host "COMPLETE [$Completed/6] RQ5 / $($Item.Environment)"
        } else {
          Write-Warning "FAILED [$Completed/6] RQ5 / $($Item.Environment) / exit $($Item.Process.ExitCode); see $($Item.Err)"
          [void]$Failures.Add($Item.Environment)
        }
        [void]$Active.Remove($Item)
        Save-Active
      }
      if($Active.Count -gt 0){Start-Sleep -Seconds 2}
    }
    if($Failures.Count -gt 0){throw "$($Failures.Count) RQ5 environment tasks failed. Logs: $LogRoot"}
    Invoke-Rq5Report $true
    Write-Host "RQ5 completed-data report is ready. Logs: $LogRoot"
    return
  } finally {
    foreach($Item in @($Active)){
      try {
        $Item.Process.Refresh()
        if(-not $Item.Process.HasExited){
          & taskkill.exe /PID $Item.Process.Id /T /F 2>$null | Out-Null
        }
      } catch {}
    }
    if($OwnsState){Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue}
    if($null -ne $Lock){$Lock.Dispose()}
  }
}
foreach($Environment in $Environments){
  $Jobs=@()
  if($Environment -eq 'BipedalWalker'){
    $Jobs+= ,@('sa_tcg_rq5_mr1to3',$ShortRelations)
  }else{
    # The RQ5 report reuses the main-study SA-TCG arm for MR1--MR3 in these
    # five environments. Re-enter its resumable pipeline so any missing cells
    # are filled while already completed result files remain untouched.
    $Jobs+= ,@('sa_tcg_budget1000_once_all120',$ShortRelations)
  }
  $Jobs+= ,@('sa_star_rq5_mr1to3',$ShortRelations)
  $RepeatRules=if($Environment -eq 'CartPole'){
    Join-Path $Root "$Environment\mr_v2\profiles\repeatability\rules_search_mr45\suite_rules.json"
  }else{
    Join-Path $Root "$Environment\mr_v2\profiles\repeatability\rules\suite_rules.json"
  }
  if(Test-Path -LiteralPath $RepeatRules){
    $Jobs+= ,@('sa_tcg_rq5_mr45','MR4,MR5')
    $Jobs+= ,@('sa_star_rq5_mr45','MR4,MR5')
  }else{
    Write-Warning "$Environment MR4/MR5 skipped because original-only repeatability rules are unavailable."
  }
  foreach($Job in $Jobs){
    $Launcher=Join-Path $Root "$Environment\$($Job[0])\run.ps1"
    Write-Host "RUN $Environment / $($Job[0]) / $($Job[1])"
    & $Launcher -Stage Run -Workers $Workers -LimitMutants $LimitMutants -Runs 1 -Relations $Job[1]
    if($LASTEXITCODE){exit $LASTEXITCODE}
  }
}
if(-not $SkipSummary){Invoke-Rq5Report $true}
