# Runs a fine-tune round end to end, resumably: run it again after a crash or power loss and it continues.
#
#   powershell -ExecutionPolicy Bypass -File scripts/finetune_run.ps1 -Phase data    # generate, judge, replay, build
#   powershell -ExecutionPolicy Bypass -File scripts/finetune_run.ps1 -Phase train   # LoRA training + GGUF export
#
# Every step is resumable on its own (dialogues and verdicts are appended one fsync'd line at a time and repaired on
# resume; training saves <out>/checkpoint.pt every 25 steps). A finished step leaves a marker in <Out>/.done/ and is
# skipped on the next run. Logs are appended to data/finetune/<run>-<step>.log, the step timeline to
# data/finetune/<run>-pipeline.log. Defaults are the LoRA v2 round (docs/SETUP.md step 7).
param(
    [ValidateSet('data', 'train')][string]$Phase = 'data',
    [string]$Run = 'v2',
    [string]$From = 'v1',
    [string]$Config = 'configs/bench/strix-igpu.yaml',
    [int]$N = 1400,
    [int]$Seed = 21,
    [string]$Weights = 'new=3',
    [int]$Imatrix = 200
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

# Keep Windows from sleeping on idle for the whole run, not only inside each step: on 2026-12-09 the machine
# entered modern standby on idle while a step ran (the step's own request kept it working) and fell asleep for
# five hours in the gap before the next step. ES_CONTINUOUS | ES_SYSTEM_REQUIRED; released when this script exits.
Add-Type -Namespace OvaRun -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[OvaRun.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

$out = "data/finetune/$Run"
$done = "$out/.done"
New-Item -ItemType Directory -Force $done | Out-Null
$timeline = "data/finetune/$Run-pipeline.log"

function Write-Timeline([string]$text) {
    Add-Content -Encoding utf8 -Path $timeline -Value ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $text)
}

function Invoke-Step([string]$name, [string]$command) {
    if (Test-Path "$done/$name") {
        Write-Timeline "skip $name (done before)"
        return
    }
    Write-Timeline "start $name"
    # cmd /c: native stderr goes to the log as plain text (PowerShell 5.1 would wrap it in error records)
    cmd /c "$command >> data\finetune\$Run-$name.log 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Write-Timeline "FAILED $name (exit $LASTEXITCODE); run the script again to resume"
        exit $LASTEXITCODE
    }
    New-Item -ItemType File -Force "$done/$name" | Out-Null
    Write-Timeline "done $name"
}

$ft = "uv run python -m ova.finetune"
if ($Phase -eq 'data') {
    Invoke-Step 'generate' "$ft generate --config $Config --n $N --seed $Seed --weights $Weights --out $out"
    # a second pass writes again only the dialogues that failed on an error (writer or tokenizer down)
    Invoke-Step 'generate-retry' "$ft generate --config $Config --n $N --seed $Seed --weights $Weights --out $out"
    Invoke-Step 'judge' "$ft judge --config $Config --out $out"
    Invoke-Step 'judge-retry' "$ft judge --config $Config --out $out"
    Invoke-Step 'replay' "$ft replay --from data/finetune/$From --out $out --config $Config"
    Invoke-Step 'build' "$ft build --out $out"
}
else {
    $py = 'bin\venv-train\Scripts\python.exe'
    Invoke-Step 'train' "$py -I scripts/train_lora.py --data $out/dataset --out models/llm/ft/$Run --imatrix $Imatrix"
}
Write-Timeline "phase $Phase finished"
