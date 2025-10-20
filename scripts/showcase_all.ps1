param(
  [int]$n = 50000,
  [string]$ulbPath = "data/creditcard.csv",
  [string]$python = "python",
  [string]$readme = "README.md"
)

& $python "scripts/generate_figures.py" --synth --n $n
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-Path $ulbPath) {
  & $python "scripts/generate_figures.py" --ulb --ulb-path $ulbPath
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
  Write-Host "ULB dataset not found at $ulbPath; skipping ULB figures." -ForegroundColor Yellow
}

& $python "scripts/update_readme_metrics.py" --readme $readme
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done. Figures generated and README updated." -ForegroundColor Green

