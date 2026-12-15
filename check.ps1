$ErrorActionPreference = "Stop"
Write-Host "1/3 Running Ruff static linter..." -ForegroundColor Cyan
ruff check --select E9,F63,F7,F82 .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "2/3 Running pytest invariant & zero-lookahead suite..." -ForegroundColor Cyan
pytest -q test_suite.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "3/3 Checking git status..." -ForegroundColor Cyan
git status -s
Write-Host "`nALL CHECKS PASSED - Safe to run sweeps or push." -ForegroundColor Green