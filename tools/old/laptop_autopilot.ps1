# Runs the physics training queue on the laptop without anyone watching (see PHYSICS_LAPTOP.md).
#
#   - keeps the laptop awake on mains power (no sleep, no hibernate, closing the lid does nothing);
#   - starts tools/physics_queue.py and starts it again if it stops before all runs are done
#     (it continues from the last checkpoint); gives up after 10 quick failures in a row;
#   - then runs tools/physics_lesson_tests.py the same way (E4 extra: the grid networks on 12 lessons,
#     grid and physics, no training; a few hours);
#   - then tools/physics_extra_queue.py (E4 extra: E3's grid setup repeated on physics tutl1a_bottom for
#     all 3 methods, then a short physics course for shared PPO; runs that cannot end by Thu 11:00 are skipped);
#   - every 30 minutes copies the results to Desktop\physics_results_for_training_PC\;
#   - on Thu 24 Dec 11:00 (report deadline is noon) and at the end also makes
#     Desktop\physics_results_for_training_PC.zip;
#   - at the end puts the power settings back and removes its scheduled task.
#
# Started at every logon by the scheduled task "fbwg physics training", so a restart carries on.
# Its own log: results\logs\laptop_autopilot.log. Training log: results\logs\physics_queue.log.

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'python' }
$QueueLog = Join-Path $Root 'results\logs\physics_queue.log'
$AutoLog = Join-Path $Root 'results\logs\laptop_autopilot.log'
$Desktop = [Environment]::GetFolderPath('Desktop')
$Out = Join-Path $Desktop 'physics_results_for_training_PC'
$Zip = "$Out.zip"
$TaskName = 'fbwg physics training'
$Deadline = Get-Date '2026-12-24 11:00'
$SubButtons = '4f971e89-eebd-4455-a8de-9e59040e7347'
$LidAction = '5ca83367-6e45-459f-a27b-476b1d01c936'
$LidBefore = 1   # "Sleep", the value on this laptop before the training

function Write-Note($msg) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm'), $msg
    New-Item -ItemType Directory -Force (Split-Path $AutoLog) | Out-Null
    Add-Content -Path $AutoLog -Value $line -Encoding utf8
    Write-Host $line
}

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@

function Set-Awake {
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED: "busy" for as long as this script runs.
    # Modern Standby on idle paused the training once (22 Dec 21:53 - 23 Dec 00:31), so the screen stays on too.
    [Win32.Power]::SetThreadExecutionState([uint32]'0x80000003') | Out-Null
    powercfg /change monitor-timeout-ac 0 | Out-Null
    powercfg /change standby-timeout-ac 0 | Out-Null
    powercfg /change hibernate-timeout-ac 0 | Out-Null
    powercfg /setacvalueindex SCHEME_CURRENT $SubButtons $LidAction 0 | Out-Null
    powercfg /setactive SCHEME_CURRENT | Out-Null
}

function Restore-Power {
    [Win32.Power]::SetThreadExecutionState([uint32]'0x80000000') | Out-Null
    powercfg /change monitor-timeout-ac 30 | Out-Null
    powercfg /change standby-timeout-ac 30 | Out-Null
    powercfg /change hibernate-timeout-ac 30 | Out-Null
    powercfg /setacvalueindex SCHEME_CURRENT $SubButtons $LidAction $LidBefore | Out-Null
    powercfg /setactive SCHEME_CURRENT | Out-Null
    Write-Note 'power settings back to normal (screen off, sleep and hibernate after 30 min, lid = sleep)'
}

# The two stages: the planned queue, then the E4 extra (lesson tests, no training).
# Each writes "=== <name> started" and "=== <name> done" lines into physics_queue.log.
$Stages = @(
    @{ Name = 'physics queue'; Script = 'physics_queue.py'; Out = 'physics_queue' },
    @{ Name = 'lesson tests'; Script = 'physics_lesson_tests.py'; Out = 'lesson_tests' },
    @{ Name = 'extra physics training'; Script = 'physics_extra_queue.py'; Out = 'physics_extra' }
)

function Test-StageDone($stage) {
    if (-not (Test-Path $QueueLog)) { return $false }
    $lines = Get-Content $QueueLog
    $started = ($lines | Select-String "=== $($stage.Name) started" | Select-Object -Last 1).LineNumber
    $done = ($lines | Select-String "=== $($stage.Name) done" | Select-Object -Last 1).LineNumber
    return [bool]($done -and ((-not $started) -or $done -gt $started))
}

function Get-StageProcess($stage) {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like "*$($stage.Script)*" -and $_.CommandLine -notlike '*--list*' }
}

function Copy-Results {
    New-Item -ItemType Directory -Force (Join-Path $Out 'results\data'), (Join-Path $Out 'results\logs') | Out-Null
    foreach ($f in 'results\data\physics_results.csv', 'results\data\physics_lesson_tests.csv',
                   'results\logs\physics_queue.log', 'results\logs\laptop_autopilot.log',
                   'tools\laptop_autopilot.ps1', 'tools\physics_lesson_tests.py', 'tools\physics_extra_queue.py',
                   'PLAN_3_WEEKS.md', 'HUMAN_INPUT.md') {
        New-Item -ItemType Directory -Force (Split-Path (Join-Path $Out $f)) | Out-Null
        $src = Join-Path $Root $f
        if (Test-Path $src) { Copy-Item $src (Join-Path $Out $f) -Force }
    }
    foreach ($top in 'runs', 'checkpoints') {
        Get-ChildItem (Join-Path $Root $top) -Directory -Filter 'phys_*' -ErrorAction SilentlyContinue | ForEach-Object {
            robocopy $_.FullName (Join-Path $Out "$top\$($_.Name)") /MIR /R:2 /W:5 /NFL /NDL /NJH /NJS /NP | Out-Null
        }
    }
}

function New-ResultsZip {
    Copy-Results
    try {
        Compress-Archive -Path (Join-Path $Out '*') -DestinationPath $Zip -Force -ErrorAction Stop
        Write-Note "results zipped: $Zip"
    } catch { Write-Note "zip failed: $_" }
}

Write-Note "autopilot started (python: $Py)"
Set-Awake
$quickFails = 0
$lastCopy = Get-Date
$deadlineZip = $false

foreach ($stage in $Stages) {
    $quickFails = 0
    while (-not (Test-StageDone $stage)) {
        $p = Get-StageProcess $stage | Select-Object -First 1
        if ($p) {
            $proc = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
            Write-Note "$($stage.Name) already running (pid $($p.ProcessId)), watching it"
        } else {
            $proc = Start-Process -FilePath $Py -ArgumentList '-u', "tools/$($stage.Script)", '--workers', '3' `
                -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
                -RedirectStandardOutput (Join-Path $Root "results\logs\$($stage.Out)_stdout.txt") `
                -RedirectStandardError (Join-Path $Root "results\logs\$($stage.Out)_stderr.txt")
            Write-Note "$($stage.Name) started (pid $($proc.Id))"
        }
        $began = Get-Date
        while ($proc -and -not $proc.HasExited) {
            Start-Sleep -Seconds 60
            if (((Get-Date) - $lastCopy).TotalMinutes -ge 30) { Copy-Results; $lastCopy = Get-Date }
            if (-not $deadlineZip -and (Get-Date) -ge $Deadline) {
                Write-Note 'report deadline snapshot (the runs go on)'
                New-ResultsZip
                $deadlineZip = $true
            }
        }
        Copy-Results; $lastCopy = Get-Date
        if (Test-StageDone $stage) { break }
        if (((Get-Date) - $began).TotalMinutes -lt 10) { $quickFails++ } else { $quickFails = 0 }
        Write-Note "$($stage.Name) stopped before the end (quick failures in a row: $quickFails); see results\logs\$($stage.Out)_stderr.txt"
        if ($quickFails -ge 10) {
            Write-Note "GAVE UP: $($stage.Name) keeps crashing. Fix it, then run this script again."
            New-ResultsZip
            Restore-Power
            exit 1
        }
        Start-Sleep -Seconds 120
    }
    Write-Note "$($stage.Name): done"
}

Write-Note 'all physics runs and tests done'
New-ResultsZip
Restore-Power
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
Write-Note 'scheduled task removed; autopilot finished'
