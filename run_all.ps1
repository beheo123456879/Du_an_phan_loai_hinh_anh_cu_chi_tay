# Chạy toàn bộ quy trình: chuẩn bị dữ liệu -> huấn luyện -> so sánh.
#   .\run_all.ps1 -HagridDir D:\HaGRID
#   .\run_all.ps1 -HagridDir D:\HaGRID -CustomDir data/custom   # thêm đánh giá trên ảnh tự chụp
#   .\run_all.ps1 -SkipPrepare                                    # đã có data/processed
param(
    [string]$HagridDir = "",
    [string]$CustomDir = "",
    [switch]$SkipPrepare
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Run([string]$cmd) {
    Write-Host "`n>>> $cmd" -ForegroundColor Cyan
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "Lỗi khi chạy: $cmd" }
}

$custom = if ($CustomDir) { "--custom_dir $CustomDir" } else { "" }

if (-not $SkipPrepare) {
    if (-not $HagridDir) { throw "Cần -HagridDir <thư mục HaGRID> (hoặc -SkipPrepare nếu đã có data/processed)" }
    $ann = Get-ChildItem $HagridDir -Recurse -Filter like.json | Select-Object -First 1
    if (-not $ann) { throw "Không tìm thấy file annotation like.json trong $HagridDir" }
    Run "python -m src.data.prepare_hagrid --ann_dir `"$($ann.DirectoryName)`" --img_dir `"$HagridDir`" --out_dir data/processed"
    Run "python -m src.data.split --data_dir data/processed"
}

Run "python -m src.train_classical --model svm rf knn $custom"
Run "python -m src.train_dl --model cnn --epochs 40 $custom"
foreach ($m in "mobilenet_v2", "efficientnet_b0", "resnet50") {
    Run "python -m src.train_dl --model $m --strategy finetune $custom"
}
Run "python -m src.compare_results"
Run "python -m src.gradcam --ckpt outputs/mobilenet_v2_finetune/best.pt --n 16"
Write-Host "`nXong! Xem kết quả trong outputs/comparison.png" -ForegroundColor Green
