# Launch Patram 1.5 page reading on Hugging Face Jobs.
#
#   pwsh scripts/launch_gpu_read.ps1 -Smoke                 # 3 pages x 2 conditions, prints replies (~$0.5)
#   pwsh scripts/launch_gpu_read.ps1 -Shards 4              # full corpus, 4 parallel jobs
#   pwsh scripts/launch_gpu_read.ps1 -Shards 4 -Flavor l40sx1
#
# Needs: `hf auth login` done on this machine with a token that can read the gated model,
# and a positive credit balance on the account (Jobs are billed per minute).
# The token is read into this process's environment only; it is never printed.
param(
    [switch]$Smoke,
    [int]$Shards = 4,
    [string]$Flavor = "a100-large",
    [string]$Tasks = "card,markdown",
    [string]$Conditions = "clean,photo",
    [string]$Timeout = "3h"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$who = hf auth whoami --format json 2>$null | ConvertFrom-Json
if (-not $who) { throw "Not logged in. Run: hf auth login" }
$user = $who.name
if (-not $env:HF_TOKEN) {
    $tokenFile = Join-Path $HOME ".cache\huggingface\token"
    if (-not (Test-Path $tokenFile)) { throw "No token file at $tokenFile" }
    $env:HF_TOKEN = (Get-Content $tokenFile -Raw).Trim()
}

# Inputs: page images plus pages.jsonl, synced to a private bucket by the -v flag below.
Copy-Item data\pages.jsonl data\pages\pages.jsonl -Force
$outBucket = "$user/kahaan-reads"
hf buckets info $outBucket *> $null
if ($LASTEXITCODE -ne 0) { hf buckets create kahaan-reads --private | Out-Null }

$common = @("--flavor", $Flavor, "--timeout", $Timeout, "--secrets", "HF_TOKEN",
            "-v", "./data/pages:/pages", "-v", "hf://buckets/${outBucket}:/out", "-d")
if ($Smoke) {
    $id = hf jobs uv run @common --name kahaan-smoke scripts/gpu_read.py --pages /pages --out /out/smoke --smoke
    "smoke job: $id"
} else {
    for ($i = 0; $i -lt $Shards; $i++) {
        $id = hf jobs uv run @common --name "kahaan-read-$i" scripts/gpu_read.py --pages /pages --out /out/full `
            --tasks $Tasks --conditions $Conditions --shard $i --num-shards $Shards
        "shard ${i}: $id"
    }
}
"follow with: hf jobs logs <job_id>    |    fetch with: hf buckets sync hf://buckets/$outBucket ./results/gpu"
