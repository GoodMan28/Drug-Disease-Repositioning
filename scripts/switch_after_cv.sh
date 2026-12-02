# Waits for the CV runs, stops the first runner before the 5x ablation, builds the
# draft figures/statistics/tables, then starts the long runs (ablation, full LODO).
cd "$(dirname "$0")/.."
P=results/logs/progress_stats.txt
until grep -qE "START F_ablation|FAILED" "$P"; do sleep 20; done
if grep -q FAILED "$P"; then echo "A step failed"; cat "$P"; exit 1; fi
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='powershell.exe'\" | Where-Object { \$_.CommandLine -like '*run_stats.ps1*' } | ForEach-Object { taskkill /PID \$_.ProcessId /T /F }"
sed -i 's/^START F_ablation.*$/MOVED F_ablation to run after the draft/' "$P"
# restore the earlier 1-repeat ablation in case the stopped step had begun writing
cp results_backup_before_stats/Fdataset/ablation_cv5/* results/Fdataset/ablation_cv5/
.venv/Scripts/python.exe scripts/08_make_figures.py > results/logs/stats_figures.log 2> results/logs/stats_figures.err || exit 1
.venv/Scripts/python.exe scripts/09_statistics.py > results/logs/stats_stats.log 2> results/logs/stats_stats.err || exit 1
# keep the draft-time results: the long runs overwrite ablation/LODO files later
rm -rf results_draft_snapshot && cp -r results results_draft_snapshot
powershell.exe -NoProfile -Command "Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File scripts\run_after_cv.ps1' -WindowStyle Minimized"
echo "- $(date '+%F %H:%M') Phase B (CV part) and Phase C done; ablation + full LODO started" >> report/PROGRESS.md
echo DRAFT_RESULTS_READY; cat "$P"
