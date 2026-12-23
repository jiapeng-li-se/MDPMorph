param(
    [ValidateSet('All','CartPole','LunarLander','BipedalWalker','Highway-Parking','HalfCheetah','FetchReachDense')]
    [string]$Environment = 'All'
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Jobs = @(
    @{ Name='CartPole'; Python="$Root\CartPole\.venv\Scripts\python.exe" },
    @{ Name='LunarLander'; Python="$Root\LunarLander\.venv\Scripts\python.exe" },
    @{ Name='BipedalWalker'; Python="$Root\BipedalWalker\.venv\Scripts\python.exe" },
    @{ Name='Highway-Parking'; Python="$Root\Highway-Parking\.venv\Scripts\python.exe" },
    @{ Name='HalfCheetah'; Python="$Root\HalfCheetah\.venv-gpu\Scripts\python.exe" },
    @{ Name='FetchReachDense'; Python="$(Split-Path -Parent $Root)\.venv-fetchreach\Scripts\python.exe" }
)

foreach ($Job in $Jobs) {
    if ($Environment -ne 'All' -and $Environment -ne $Job.Name) { continue }
    if (-not (Test-Path -LiteralPath $Job.Python)) { throw "Python not found: $($Job.Python)" }
    $Config = "$Root\$($Job.Name)\mr_test_cases\config.json"
    Write-Host "Generating MR source test cases for $($Job.Name)"
    & $Job.Python "$Root\generate_mr_test_cases.py" --config $Config
    if ($LASTEXITCODE -ne 0) { throw "Generation failed for $($Job.Name)" }
    & $Job.Python "$Root\enrich_mr_test_cases.py" --config $Config
    if ($LASTEXITCODE -ne 0) { throw "Trajectory enrichment failed for $($Job.Name)" }
}
