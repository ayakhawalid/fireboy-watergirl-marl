# Physics training on a second machine (CPU only)

The physics version trains on the CPU, so any laptop works; no GPU is needed. One command runs
everything (`tools/physics_queue.py`): it can be stopped and started again at any time.

## 1. On the training PC

1. Commit and push the code (`train_physics.py`, `tools/physics_queue.py`).
2. Copy `physics_laptop_checkpoints.zip` (on the training PC's Desktop, 34 MB) to the laptop, for
   example with a USB stick. It holds the three grid networks after the course, which are not in git.

## 2. On the laptop (PowerShell, in the folder where the project should go)

```powershell
git clone https://github.com/ayakhawalid/fireboy-watergirl-marl.git   # or `git pull` in an existing copy
cd fireboy-watergirl-marl
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install pygame numpy pyyaml matplotlib
Expand-Archive <path>\physics_laptop_checkpoints.zip -DestinationPath .
python tools/physics_queue.py --list                    # must say "found" three times
```

Python 3.12 is the safest choice (on 3.14, install `pygame-ce` instead of `pygame`). The CPU build of
torch is enough; the laptop's GPU would not make it faster.

## 3. Keep the laptop awake, then start

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
python -u tools/physics_queue.py --workers 3
```

- Keep it plugged in, with the lid open (or set "When I close the lid" to "Do nothing"), and with air
  under it: a hot laptop slows down.
- `--workers 3` on a 4-core CPU: 3 processes run the games, and the network update uses all cores
  between rollouts.
- Afterwards: `powercfg /change standby-timeout-ac 30` and `powercfg /change hibernate-timeout-ac 30`.

**Unattended instead (used on 21–24 Dec):** `tools/old/laptop_autopilot.ps1` does steps 3 to 5 by itself:
it keeps the laptop awake on mains power (also the screen, so Modern Standby cannot pause the training),
restarts the queue after a crash, then runs the E4 extras (`tools/physics_lesson_tests.py`,
`tools/physics_extra_queue.py`), copies the results to `Desktop\physics_results_for_training_PC\` every
30 minutes, zips them at the deadline and at the end, and puts the power settings back. Start it at every
logon with a scheduled task (the script removes the task when it is done):

```powershell
$a = New-ScheduledTaskAction -Execute powershell.exe -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PWD\tools\old\laptop_autopilot.ps1`""
$s = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'fbwg physics training' -Action $a -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME) -Settings $s
Start-ScheduledTask -TaskName 'fbwg physics training'
```

Do not close the lid or press the power button while it runs. Its log: `results/logs/laptop_autopilot.log`.

## 4. What runs, and how long

| # | Run | Steps | About |
|---|---|---|---|
| 1 | Zero-shot: the 3 grid networks on physics level 1, no physics training | – | 10 min |
| 2 | `phys_scratch_walk`: shared PPO from scratch on `tut1_walk` | 2M | 2–4 h |
| 3 | `phys_ft_shared_01`: the grid network trained further on physics level 1 | 10M | 11–18 h |
| 4 | `phys_ft_mappo_01` | 10M | 11–18 h |
| 5 | `phys_ft_ippo_01` | 10M | 11–18 h |

About 35–55 hours in all (150–250 steps per second, measured on the training PC and estimated for the
laptop). The report needs the results by **Thu 24 Dec noon**; whatever has finished by then goes in.
Progress: `results/logs/physics_queue.log`, and `python tools/physics_queue.py --list`.

## 5. Bring the results back

Copy these to the training PC (or commit and push the first two):

- `results/data/physics_results.csv` (test results), `results/logs/physics_queue.log`
- `runs/phys_*/` (training logs) and `checkpoints/phys_*/` (networks, for the release)
