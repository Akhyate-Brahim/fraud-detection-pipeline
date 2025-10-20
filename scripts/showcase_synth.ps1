param(
  [int]$n = 50000,
  [string]$python = "python",
  [string]$readme = "README.md"
)

& $python "scripts/generate_figures.py" --synth --n $n
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python "scripts/update_readme_metrics.py" --readme $readme
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done. Figures under reports/figures/synth and README updated." -ForegroundColor Green

