param(
  [Parameter(Mandatory=$true)]
  [ValidateSet('Inventory','Run','Summarize')]
  [string]$Stage,

  [ValidateSet('Random','SimpleGA','SA-TCG','SA-TCG-Tuned')]
  [string[]]$Algorithms=@('Random','SimpleGA','SA-TCG'),

  [ValidateSet('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')]
  [string[]]$Environments=@('FetchReachDense','CartPole','LunarLander','HalfCheetah','Highway-Parking','BipedalWalker'),

  [ValidateRange(1,6)][int]$MaxConcurrent=6,
  [ValidateRange(1,4)][int]$Workers=1,
  [int]$LimitMutants=0,
  [int]$Runs=0,
  [string]$Relations='all',
  [switch]$DryRun
)

$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Workspace=(Split-Path $Root -Parent)
$MethodDirectories=@{
  'Random'='random_baseline'
  'SimpleGA'='simple_ga'
  'SA-TCG'='sa_tcg'
  'SA-TCG-Tuned'='sa_tcg_tuned'
}

# Run all selected algorithms for the same environment as one scheduling
# group. Environment groups are ordered from the historically fastest to the
# slowest so that shorter environments finish first. With the default settings,
# two environments (three algorithms each) run concurrently.
$Pending=New-Object System.Collections.ArrayList
foreach($Environment in $Environments){
  foreach($Algorithm in $Algorithms){
    $Directory=$MethodDirectories[$Algorithm]
    $Script=Join-Path $Root "$Environment\$Directory\run.ps1"
    if(-not (Test-Path -LiteralPath $Script)){
      throw "Missing launcher for $Algorithm / $Environment`: $Script"
    }
    [void]$Pending.Add([pscustomobject]@{
      Algorithm=$Algorithm
      Environment=$Environment
      Script=$Script
    })
  }
}

$Stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$LauncherLogs=Join-Path $Root "search_run_logs\$Stamp`_$($Stage.ToLowerInvariant())"
New-Item -ItemType Directory -Path $LauncherLogs -Force | Out-Null

function Build-Arguments($Task){
  return @(
    '-NoProfile','-ExecutionPolicy','Bypass','-File',$Task.Script,
    '-Stage',$Stage,'-Workers',$Workers,'-LimitMutants',$LimitMutants,
    '-Runs',$Runs,'-Relations',$Relations
  )
}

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

if($DryRun){
  Write-Host "DRY RUN: $($Pending.Count) tasks; maximum concurrent=$MaxConcurrent"
  Write-Host "Environment order (fastest first): $($Environments -join ', ')"
  Write-Host "Scheduling policy: all selected algorithms for an environment start together"
  foreach($Task in $Pending){
    Write-Host "$($Task.Algorithm) / $($Task.Environment) -> $($Task.Script)"
  }
  exit 0
}

$Active=New-Object System.Collections.ArrayList
$Failures=New-Object System.Collections.ArrayList
$Completed=0
$Total=$Pending.Count
$TasksPerEnvironment=$Algorithms.Count
if($MaxConcurrent -lt $TasksPerEnvironment){
  throw "MaxConcurrent ($MaxConcurrent) must be at least the number of selected algorithms ($TasksPerEnvironment)."
}
$MaxActiveEnvironments=[Math]::Max(1,[Math]::Floor($MaxConcurrent / $TasksPerEnvironment))

while($Pending.Count -gt 0 -or $Active.Count -gt 0){
  # A new environment starts only when an entire environment slot is free.
  # This keeps Random, SimpleGA, and SA-TCG aligned on the same environment.
  $ActiveEnvironmentCount=@($Active | ForEach-Object {$_.Task.Environment} | Select-Object -Unique).Count
  while($ActiveEnvironmentCount -lt $MaxActiveEnvironments -and $Pending.Count -gt 0){
    $NextEnvironment=$Pending[0].Environment
    $Group=@($Pending | Where-Object {$_.Environment -eq $NextEnvironment})
    if(($Active.Count + $Group.Count) -gt $MaxConcurrent){break}
    Write-Host "LAUNCH ENVIRONMENT GROUP: $NextEnvironment / $($Group.Count) algorithms"
    foreach($Task in $Group){
      [void]$Pending.Remove($Task)
      $SafeName=("{0}_{1}" -f $Task.Environment,$Task.Algorithm) -replace '[^A-Za-z0-9_-]','_'
      $Stdout=Join-Path $LauncherLogs "$SafeName.out.log"
      $Stderr=Join-Path $LauncherLogs "$SafeName.err.log"
      $ExitCodeFile=Join-Path $LauncherLogs "$SafeName.exitcode"
      $EncodedCommand=Build-EncodedCommand $Task $ExitCodeFile
      Write-Host "LAUNCH $($Task.Algorithm) / $($Task.Environment) / $Stage"
      $Process=Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden `
        -WorkingDirectory $Workspace -ArgumentList @(
          '-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand',$EncodedCommand
        ) `
        -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
      [void]$Active.Add([pscustomobject]@{
        Task=$Task; Process=$Process; Stdout=$Stdout; Stderr=$Stderr
        ExitCodeFile=$ExitCodeFile
      })
    }
    $ActiveEnvironmentCount++
  }

  $Finished=@()
  foreach($Item in @($Active)){
    $Item.Process.Refresh()
    if($Item.Process.HasExited){$Finished += $Item}
  }
  foreach($Item in $Finished){
    [void]$Active.Remove($Item)
    # WaitForExit flushes redirected streams and makes ExitCode reliable on
    # Windows; without it PowerShell can occasionally display a blank code.
    $Item.Process.WaitForExit()
    $ExitCode=$null
    if(Test-Path -LiteralPath $Item.ExitCodeFile){
      $ExitCode=[int](Get-Content -LiteralPath $Item.ExitCodeFile -Raw)
    }else{
      try{$ExitCode=$Item.Process.ExitCode}catch{$ExitCode=$null}
    }
    if($null -eq $ExitCode){
      $ExitCode=if((Get-Item -LiteralPath $Item.Stderr).Length -eq 0){0}else{1}
    }
    $Completed++
    if($ExitCode -eq 0){
      Write-Host "COMPLETE [$Completed/$Total] $($Item.Task.Algorithm) / $($Item.Task.Environment)"
    }else{
      Write-Error "FAILED [$Completed/$Total] $($Item.Task.Algorithm) / $($Item.Task.Environment) / exit $ExitCode; see $($Item.Stderr)" -ErrorAction Continue
      [void]$Failures.Add($Item)
    }
  }
  if($Active.Count -gt 0 -and $Finished.Count -eq 0){Start-Sleep -Seconds 1}
}

if($Failures.Count -gt 0){
  Write-Error "$($Failures.Count) of $Total tasks failed. Launcher logs: $LauncherLogs"
  exit 1
}
Write-Host "ALL $Total SEARCH TASKS COMPLETE / $Stage"
Write-Host "Launcher logs: $LauncherLogs"
