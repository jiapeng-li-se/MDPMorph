param(
  [ValidateSet('CandidateCases','SelectCases','CornerCases','Cases','ThresholdData','Fit','MR3Eligibility','Inventory','Original','ValidateOriginal','Mutants','RuntimeFaults','Summarize')][string]$Stage,
  [ValidateSet('Small','Medium','Large','Compliant','Stochastic','Repeatability','Corner','FixedMR345')][string]$Profile='Medium',
  [ValidateRange(1,4)][int]$Workers=1,
  [int]$LimitMutants=0,
  [switch]$AllowFailedOriginalGate,
  [switch]$Sequential
)
$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
$Workspace=(Split-Path $Root -Parent)
$Environments=@('CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')

if($Sequential){
  foreach($Environment in $Environments){
    Write-Host "===== $Environment / $Stage / $Profile / sequential ====="
    $Script=Join-Path $Root "$Environment\mr_v2\run.ps1"
    $Arguments=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$Script,
      '-Stage',$Stage,'-Profile',$Profile,'-Workers',$Workers,'-LimitMutants',$LimitMutants)
    if($AllowFailedOriginalGate){$Arguments += '-AllowFailedOriginalGate'}
    & powershell @Arguments
    if($LASTEXITCODE){exit $LASTEXITCODE}
  }
  exit 0
}

if($Workers -gt 1){
  Write-Warning "Six environments will run concurrently. Workers=$Workers means up to $($Workers * $Environments.Count) model jobs; Workers=1 is recommended."
}

$Children=@()
foreach($Environment in $Environments){
  $Script=Join-Path $Root "$Environment\mr_v2\run.ps1"
  Write-Host "LAUNCH $Environment / $Stage / $Profile"
  $Arguments=@(
    '-NoProfile','-ExecutionPolicy','Bypass','-File',$Script,
    '-Stage',$Stage,'-Profile',$Profile,'-Workers',$Workers,
    '-LimitMutants',$LimitMutants
  )
  if($AllowFailedOriginalGate){$Arguments += '-AllowFailedOriginalGate'}
  # A separate visible PowerShell lets the user inspect progress or press
  # Ctrl+C for one environment without stopping the other five.
  $Process=Start-Process -FilePath 'powershell.exe' -WorkingDirectory $Workspace `
    -ArgumentList $Arguments -PassThru
  $Children += [pscustomobject]@{Environment=$Environment;Process=$Process}
}

$Failed=@()
foreach($Child in $Children){
  $Child.Process.WaitForExit()
  $Code=$Child.Process.ExitCode
  if($Code -eq 0){
    Write-Host "COMPLETE $($Child.Environment) / $Stage"
  }else{
    Write-Error "FAILED $($Child.Environment) / $Stage / exit code $Code" -ErrorAction Continue
    $Failed += $Child.Environment
  }
}
if($Failed.Count -gt 0){
  Write-Error "Stage $Stage failed for: $($Failed -join ', ')"
  exit 1
}
Write-Host "ALL SIX ENVIRONMENTS COMPLETE / $Stage / $Profile"




