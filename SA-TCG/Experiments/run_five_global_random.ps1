param(
  [ValidateSet('Inventory','Run','Summarize')][string]$Stage='Run',
  [ValidateRange(1,5)][int]$MaxConcurrent=3,
  [ValidateRange(1,4)][int]$Workers=1,
  [int]$LimitMutants=0,
  [int]$Runs=0,
  [string]$Relations='all',
  [switch]$DryRun
)

$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Workspace=(Split-Path $Root -Parent)
$Environments=@(
  'FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking'
)
$Pending=New-Object System.Collections.ArrayList
foreach($Environment in $Environments){
  $Script=Join-Path $Root "$Environment\global_random\run.ps1"
  if(-not (Test-Path -LiteralPath $Script)){throw "Missing launcher: $Script"}
  [void]$Pending.Add([pscustomobject]@{Environment=$Environment;Script=$Script})
}

if($DryRun){
  Write-Host "DRY RUN: $($Pending.Count) GlobalRandom tasks; maximum concurrent=$MaxConcurrent"
  foreach($Task in $Pending){Write-Host "$($Task.Environment) -> $($Task.Script)"}
  exit 0
}

$Stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$LauncherLogs=Join-Path $Root "search_run_logs\$Stamp`_global_random_$($Stage.ToLowerInvariant())"
New-Item -ItemType Directory -Path $LauncherLogs -Force | Out-Null
$Active=New-Object System.Collections.ArrayList
$Failures=New-Object System.Collections.ArrayList
$Completed=0
$Total=$Pending.Count

function Build-EncodedCommand($Task,$ExitCodeFile){
  $SafeScript=$Task.Script.Replace("'","''")
  $SafeRelations=$Relations.Replace("'","''")
  $SafeExitCodeFile=$ExitCodeFile.Replace("'","''")
  $Command=@"
& '$SafeScript' -Stage '$Stage' -Workers $Workers -LimitMutants $LimitMutants -Runs $Runs -Relations '$SafeRelations'
`$ChildExitCode=if(`$null -eq `$LASTEXITCODE){0}else{[int]`$LASTEXITCODE}
[System.IO.File]::WriteAllText('$SafeExitCodeFile',[string]`$ChildExitCode)
exit `$ChildExitCode
"@
  return [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Command))
}

while($Pending.Count -gt 0 -or $Active.Count -gt 0){
  while($Pending.Count -gt 0 -and $Active.Count -lt $MaxConcurrent){
    $Task=$Pending[0];[void]$Pending.RemoveAt(0)
    $SafeName=("{0}_GlobalRandom" -f $Task.Environment) -replace '[^A-Za-z0-9_-]','_'
    $Stdout=Join-Path $LauncherLogs "$SafeName.out.log"
    $Stderr=Join-Path $LauncherLogs "$SafeName.err.log"
    $ExitCodeFile=Join-Path $LauncherLogs "$SafeName.exitcode"
    $EncodedCommand=Build-EncodedCommand $Task $ExitCodeFile
    Write-Host "LAUNCH GlobalRandom / $($Task.Environment) / $Stage"
    $Process=Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden `
      -WorkingDirectory $Workspace -ArgumentList @(
        '-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand',$EncodedCommand
      ) -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
    [void]$Active.Add([pscustomobject]@{
      Task=$Task;Process=$Process;Stdout=$Stdout;Stderr=$Stderr;ExitCodeFile=$ExitCodeFile
    })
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
      Write-Host "COMPLETE [$Completed/$Total] GlobalRandom / $($Item.Task.Environment)"
    }else{
      Write-Error "FAILED [$Completed/$Total] GlobalRandom / $($Item.Task.Environment) / exit $ExitCode; see $($Item.Stderr)" -ErrorAction Continue
      [void]$Failures.Add($Item)
    }
  }
  if($Active.Count -gt 0 -and $Finished.Count -eq 0){Start-Sleep -Seconds 1}
}

if($Failures.Count -gt 0){
  Write-Error "$($Failures.Count) of $Total tasks failed. Launcher logs: $LauncherLogs"
  exit 1
}
Write-Host "ALL $Total GLOBAL RANDOM TASKS COMPLETE / $Stage"
Write-Host "Launcher logs: $LauncherLogs"
