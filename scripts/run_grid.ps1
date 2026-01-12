$env:MLFLOW_TRACKING_URI = "http://localhost:5000"

$runs = @(
    @{n_estimators=300; max_depth=15; name="rf_ne300_md15"},
    @{n_estimators=300; max_depth=25; name="rf_ne300_md25"},
    @{n_estimators=800; max_depth=15; name="rf_ne800_md15"},
    @{n_estimators=800; max_depth=25; name="rf_ne800_md25"}
)

foreach ($r in $runs) {
    Write-Host "[run_grid] n_estimators=$($r.n_estimators) max_depth=$($r.max_depth) exp_name=$($r.name)"
    python -m src.train_rf_cv --n-estimators $r.n_estimators --max-depth $r.max_depth --exp-name $r.name
}
