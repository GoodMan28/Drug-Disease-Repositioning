# Runs every experiment the faculty asked for (PLAN.md, Phase B). ~9-10 h on an RTX 3050.
# Safe to stop and restart: LODO resumes from results\<Dataset>\lodo_ckpt\.
#   powershell -ExecutionPolicy Bypass -File scripts\run_stats.ps1
# Progress: results\logs\progress_stats.txt   (one line per step)
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".venv\Scripts\python.exe"
$prog = "results\logs\progress_stats.txt"
New-Item -ItemType Directory -Force results\logs | Out-Null

$steps = @(
  @("prefill",   "scripts/prefill_lodo.py"),
  @("F_cv5",     "scripts/03_evaluate.py --dataset F --protocol cv5 --repeats 5"),
  @("C_cv5",     "scripts/03_evaluate.py --dataset C --protocol cv5 --repeats 5"),
  @("F_cv10",    "scripts/03_evaluate.py --dataset F --protocol cv10 --repeats 5"),
  @("C_cv10",    "scripts/03_evaluate.py --dataset C --protocol cv10 --repeats 5"),
  @("F_ablation","scripts/04_ablation.py --dataset F --protocol cv5 --repeats 5"),
  @("figures",   "scripts/08_make_figures.py"),
  @("stats",     "scripts/09_statistics.py"),
  # --- everything above is what the first report draft needs; full LODO runs last ---
  @("F_lodo",    "scripts/03_evaluate.py --dataset F --protocol lodo"),
  @("C_lodo",    "scripts/03_evaluate.py --dataset C --protocol lodo"),
  @("figures_lodo", "scripts/08_make_figures.py"),
  @("stats_lodo",   "scripts/09_statistics.py")
)
foreach ($s in $steps) {
  $name = $s[0]
  Add-Content $prog "START $name $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
  $p = Start-Process -FilePath $py -ArgumentList ("-u " + $s[1]) -NoNewWindow -Wait -PassThru `
       -RedirectStandardOutput "results\logs\stats_$name.log" -RedirectStandardError "results\logs\stats_$name.err"
  $status = if ($p.ExitCode -eq 0) { "DONE" } else { "FAILED(exit $($p.ExitCode))" }
  Add-Content $prog "$status $name $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
}
Add-Content $prog "ALL_FINISHED $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
