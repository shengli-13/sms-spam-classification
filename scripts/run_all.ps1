param(
    [string]$Python = "D:\1_Environment\1_Anaconda_envs\ml\python.exe"
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

$env:MKL_THREADING_LAYER = "SEQUENTIAL"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

function Invoke-Step {
    param([string]$Description, [string[]]$Arguments)
    Write-Host "`n=== $Description ===" -ForegroundColor Cyan
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($LASTEXITCODE): $Description"
    }
}

Invoke-Step "Download UCI data" @("scripts/download_data.py")
Invoke-Step "Prepare deduplicated splits" @("src/prepare_data.py")
Invoke-Step "Train and select TF-IDF baselines" @("src/train_baselines.py")

Invoke-Step "Train TextCNN" @("src/train_neural.py", "--model", "textcnn", "--tag", "textcnn", "--seed", "42", "--class-weight", "none")
Invoke-Step "Train BiGRU-Attention" @("src/train_neural.py", "--model", "bigru_attention", "--tag", "bigru_attention", "--seed", "42", "--class-weight", "none")
Invoke-Step "Train Hybrid without attention" @("src/train_neural.py", "--model", "hybrid_noattn", "--tag", "hybrid_noattn", "--seed", "42", "--class-weight", "none")
foreach ($seed in 42, 43, 44) {
    Invoke-Step "Train HybridSpamNet seed $seed" @("src/train_neural.py", "--model", "hybrid", "--tag", "hybrid_nw", "--seed", "$seed", "--class-weight", "none")
}
Invoke-Step "Train HybridSpamNet with class weights" @("src/train_neural.py", "--model", "hybrid", "--tag", "hybrid_cw", "--seed", "42", "--class-weight", "balanced")

Invoke-Step "Download DistilBERT files" @("scripts/download_distilbert.py")
Invoke-Step "Fine-tune DistilBERT seed 42 (save checkpoint)" @("src/train_transformer.py", "--seed", "42", "--tag", "distilbert", "--epochs", "4", "--patience", "2", "--class-weight", "none", "--save-checkpoint")
foreach ($seed in 43, 44) {
    Invoke-Step "Fine-tune DistilBERT seed $seed" @("src/train_transformer.py", "--seed", "$seed", "--tag", "distilbert", "--epochs", "4", "--patience", "2", "--class-weight", "none")
}

Invoke-Step "Evaluate validation-selected fusion" @("src/evaluate_ensemble.py")
Invoke-Step "Compile results.json" @("src/compile_results.py")
Invoke-Step "Generate figures" @("src/make_figures.py")
Invoke-Step "Generate optional demo video" @("scripts/make_demo_video.py")
Invoke-Step "Build Word report" @("scripts/build_report.py")

Write-Host "`nPipeline completed. Report: report/学号_姓名_垃圾短信识别.docx" -ForegroundColor Green
