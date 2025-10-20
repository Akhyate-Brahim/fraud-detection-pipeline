param(
  [string]$path = "data/creditcard.csv",
  [string]$python = "python",
  [string]$readme = "README.md"
)

if (!(Test-Path $path)) {
  Write-Host "ULB dataset not found at $path" -ForegroundColor Red
  exit 1
}

& $python "scripts/generate_figures.py" --ulb --ulb-path $path
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python "scripts/update_readme_metrics.py" --readme $readme
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done. ULB figures under reports/figures/ulb and README updated." -ForegroundColor Green

