param(
  [ValidateSet('Prepare','Inventory','Run','Summarize')][string]$Stage='Run',
  [ValidateRange(1,3)][int]$MaxConcurrent=3,
  [ValidateRange(1,4)][int]$Workers=1,
  [int]$LimitMutants=0,
  [string]$Relations='MR4,MR5',
  [switch]$DryRun
)

$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Workspace=(Split-Path $Root -Parent)
$LauncherLockPath=Join-Path $Root '.run_four_mr45_repeatability.lock'
$LauncherStatePath=Join-Path $Root '.run_four_mr45_repeatability.state.json'
$LauncherLock=$null
$Active=New-Object System.Collections.ArrayList

if($Relations -ne 'MR4,MR5'){
  throw 'This isolated rerun is restricted to -Relations MR4,MR5.'
}
if($Stage -eq 'Run' -and ($MaxConcurrent * $Workers) -gt 4){
  throw 'MaxConcurrent times Workers must be at most 4 to avoid the earlier MuJoCo/page-file allocation failures.'
}
if($Stage -eq 'Prepare'){
  if($DryRun){
    Write-Host 'DRY RUN: generate isolated MR4/MR5 mutant-only search configs.'
    return
  }
  $Python=(Resolve-Path (Join-Path $Root 'CartPole\.venv\Scripts\python.exe')).Path
  $env:PYTHONPATH=$Root
  & $Python -m search_baselines.setup_mr45_repeatability_search
  if($LASTEXITCODE){throw "MR4/MR5 setup failed: exit $LASTEXITCODE"}
  Write-Host 'PREPARED mutant-only MR4/MR5 search; no original-agent execution.'
  return
}

function Stop-RecordedChildren {
  if(-not (Test-Path -LiteralPath $LauncherStatePath)){return}
  try {$Recorded=@(Get-Content -LiteralPath $LauncherStatePath -Raw | ConvertFrom-Json)}
  catch {return}
  foreach($Entry in $Recorded){
    $Process=Get-Process -Id ([int]$Entry.ProcessId) -ErrorAction SilentlyContinue
    if($null -eq $Process){continue}
    try {
      $Expected=[datetime]::Parse([string]$Entry.StartTime).ToUniversalTime()
      $Actual=$Process.StartTime.ToUniversalTime()
      if([math]::Abs(($Actual-$Expected).TotalSeconds) -le 2){
        & taskkill.exe /PID $Process.Id /T /F 2>$null | Out-Null
      }
    } catch {}
  }
  Remove-Item -LiteralPath $LauncherStatePath -Force -ErrorAction SilentlyContinue
}

function Save-ActiveChildren {
  $Rows=@($Active | ForEach-Object {
    [pscustomobject]@{
      ProcessId=$_.Process.Id
      StartTime=$_.Process.StartTime.ToUniversalTime().ToString('o')
      Environment=$_.Task.Environment
      Method=$_.Task.Method
    }
  })
  if($Rows.Count -eq 0){
    Remove-Item -LiteralPath $LauncherStatePath -Force -ErrorAction SilentlyContinue
    return
  }
  $Temp="$LauncherStatePath.tmp"
  $Rows | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $Temp -Encoding UTF8
  Move-Item -LiteralPath $Temp -Destination $LauncherStatePath -Force
}

# Only one copy of this MR4/MR5 scheduler may run at a time. Each method
# pipeline also locks its isolated output tree.
try {
  $LauncherLock=[System.IO.File]::Open(
    $LauncherLockPath,
    [System.IO.FileMode]::OpenOrCreate,
    [System.IO.FileAccess]::ReadWrite,
    [System.IO.FileShare]::None
  )
} catch [System.IO.IOException] {
  Write-Error "Another run_four_mr45_repeatability.ps1 scheduler is already running. Keep that window open and let it finish; do not start the same command twice. Lock: $LauncherLockPath"
  exit 2
}

try {
# A forcibly closed earlier launcher may have left hidden children alive.
# The PID and start-time check prevents terminating an unrelated reused PID.
Stop-RecordedChildren
$Environments=@('FetchReachDense','CartPole','LunarLander','HalfCheetah')
$Methods=@(
  [pscustomobject]@{Name='SA-TCG';Directory='sa_tcg_budget1000_once_all120_mr45_repeatability'},
  [pscustomobject]@{Name='GlobalRandom';Directory='global_random_budget1000_once_all120_mr45_repeatability'},
  [pscustomobject]@{Name='SimpleGA';Directory='simple_ga_budget1000_once_all120_mr45_repeatability'}
)
$Pending=New-Object System.Collections.ArrayList
# Environment-first ordering runs the three methods for the same environment
# together with the default MaxConcurrent=3.
foreach($Environment in $Environments){
  foreach($Method in $Methods){
    $Script=Join-Path $Root "$Environment\$($Method.Directory)\run.ps1"
    if(-not (Test-Path -LiteralPath $Script)){throw "Missing launcher: $Script. Run setup_budget1000_once_all120.py first."}
    [void]$Pending.Add([pscustomobject]@{Environment=$Environment;Method=$Method.Name;Script=$Script})
  }
}

if($DryRun){
  Write-Host "DRY RUN: $($Pending.Count) tasks; maximum concurrent=$MaxConcurrent"
  foreach($Task in $Pending){Write-Host "$($Task.Method) / $($Task.Environment) -> $($Task.Script)"}
  return
}

if($Stage -eq 'Run'){
  foreach($Environment in $Environments){
    $Profile=Join-Path $Root "$Environment\mr_v2\mr_config_repeatability.json"
    $Settings=Get-Content -LiteralPath $Profile -Raw | ConvertFrom-Json
    if(-not $Settings.assumption_compliance.transition_noise.enabled -or
       $Settings.repeatability.identity_noise_mode -ne 'independent_transition_streams'){
      throw "$Environment MR4/MR5 transition-noise configuration is invalid."
    }
    $ValidationRoot=Join-Path $Root "$Environment\mr_v2\profiles\repeatability"
    $Rules=if($Environment -eq 'CartPole'){
      Join-Path $ValidationRoot 'rules_search_mr45\suite_rules.json'
    }else{
      Join-Path $ValidationRoot 'rules\suite_rules.json'
    }
    if(-not (Test-Path -LiteralPath $Rules)){throw "$Environment rules missing: $Rules. Run -Stage Prepare first."}
    $Report=Get-Content -LiteralPath $Rules -Raw | ConvertFrom-Json
    foreach($Relation in @('MR4','MR5')){
      if(-not $Report.rules.$Relation.active){
        throw "$Environment $Relation is inactive in the fitted rules."
      }
    }
    if($Environment -eq 'CartPole'){
      Write-Warning 'CartPole MR5 has only the existing eight-suite internal validation; no external original-agent validation is run in this mutant-only protocol.'
    }
    if($Environment -eq 'HalfCheetah'){
      Write-Warning 'HalfCheetah MR5 previously had 1/10 original-agent false-positive suites; retain this limitation when reporting mutant results.'
    }
  }
}

$Stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$LauncherLogs=Join-Path $Root "search_run_logs\$Stamp`_mr45_repeatability_$($Stage.ToLowerInvariant())"
New-Item -ItemType Directory -Path $LauncherLogs -Force | Out-Null
$Failures=New-Object System.Collections.ArrayList
$Completed=0
$Total=$Pending.Count

function Build-EncodedCommand($Task,$ExitCodeFile){
  $SafeScript=$Task.Script.Replace("'","''")
  $SafeRelations=$Relations.Replace("'","''")
  $SafeExitCodeFile=$ExitCodeFile.Replace("'","''")
  $Command=@"
& '$SafeScript' -Stage '$Stage' -Workers $Workers -LimitMutants $LimitMutants -Runs 1 -Relations '$SafeRelations'
`$ChildExitCode=if(`$null -eq `$LASTEXITCODE){0}else{[int]`$LASTEXITCODE}
[System.IO.File]::WriteAllText('$SafeExitCodeFile',[string]`$ChildExitCode)
exit `$ChildExitCode
"@
  return [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Command))
}

while($Pending.Count -gt 0 -or $Active.Count -gt 0){
  while($Pending.Count -gt 0 -and $Active.Count -lt $MaxConcurrent){
    # Do not move to the next environment until every method launched for the
    # current environment has finished. This keeps resource contention and
    # timing conditions aligned across the three methods.
    if($Active.Count -gt 0 -and
       $Pending[0].Environment -ne $Active[0].Task.Environment){break}
    $Task=$Pending[0];[void]$Pending.RemoveAt(0)
    $SafeName=("{0}_{1}" -f $Task.Environment,$Task.Method) -replace '[^A-Za-z0-9_-]','_'
    $Stdout=Join-Path $LauncherLogs "$SafeName.out.log"
    $Stderr=Join-Path $LauncherLogs "$SafeName.err.log"
    $ExitCodeFile=Join-Path $LauncherLogs "$SafeName.exitcode"
    $EncodedCommand=Build-EncodedCommand $Task $ExitCodeFile
    Write-Host "LAUNCH $($Task.Method) / $($Task.Environment) / $Stage"
    $Process=Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden `
      -WorkingDirectory $Workspace -ArgumentList @(
        '-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand',$EncodedCommand
      ) -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
    [void]$Active.Add([pscustomobject]@{
      Task=$Task;Process=$Process;Stdout=$Stdout;Stderr=$Stderr;ExitCodeFile=$ExitCodeFile
    })
    Save-ActiveChildren
  }
  $Finished=@()
  foreach($Item in @($Active)){
    $Item.Process.Refresh()
    if($Item.Process.HasExited){$Finished += $Item}
  }
  foreach($Item in $Finished){
    [void]$Active.Remove($Item);$Item.Process.WaitForExit();$ExitCode=$null
    if(Test-Path -LiteralPath $Item.ExitCodeFile){
      $ExitCode=[int](Get-Content -LiteralPath $Item.ExitCodeFile -Raw)
    }else{try{$ExitCode=$Item.Process.ExitCode}catch{$ExitCode=1}}
    $Completed++
    if($ExitCode -eq 0){
      Write-Host "COMPLETE [$Completed/$Total] $($Item.Task.Method) / $($Item.Task.Environment)"
    }else{
      Write-Error "FAILED [$Completed/$Total] $($Item.Task.Method) / $($Item.Task.Environment) / exit $ExitCode; see $($Item.Stderr)" -ErrorAction Continue
      [void]$Failures.Add($Item)
    }
    Save-ActiveChildren
  }
  if($Active.Count -gt 0 -and $Finished.Count -eq 0){Start-Sleep -Seconds 1}
}

if($Failures.Count -gt 0){
  Write-Error "$($Failures.Count) of $Total tasks failed. Launcher logs: $LauncherLogs"
  exit 1
}
Write-Host "ALL $Total TASKS COMPLETE / $Stage"
Write-Host "Launcher logs: $LauncherLogs"
} finally {
  # Ctrl+C and ordinary PowerShell termination should not leave detached,
  # hidden search pipelines running after the launcher exits.
  foreach($Item in @($Active)){
    try {
      $Item.Process.Refresh()
      if(-not $Item.Process.HasExited){
        & taskkill.exe /PID $Item.Process.Id /T /F 2>$null | Out-Null
      }
    } catch {}
  }
  Remove-Item -LiteralPath $LauncherStatePath -Force -ErrorAction SilentlyContinue
  if($null -ne $LauncherLock){$LauncherLock.Dispose()}
}
