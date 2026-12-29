param(
    [string]$ExePath = "$PSScriptRoot\build\Release\VisionInspection.exe",
    [string]$NvidiaSiteDir = "C:\Users\tlsqk\anaconda3\envs\vision_ai\Lib\site-packages\nvidia"
)

if (-not (Test-Path $ExePath)) {
    Write-Error "실행 파일이 없습니다: $ExePath (먼저 Release 빌드를 완료해 주세요.)"
    exit 1
}

if (Test-Path $NvidiaSiteDir) {
    $cudaBins = Get-ChildItem -Path $NvidiaSiteDir -Directory |
        ForEach-Object { Join-Path $_.FullName "bin" } |
        Where-Object { Test-Path $_ }
    $env:PATH = ($cudaBins -join ";") + ";" + $env:PATH
    Write-Host "CUDA 12 / cuDNN 9 DLL 경로 연결 완료 ($($cudaBins.Count)개 폴더)"
} else {
    Write-Warning "vision_ai NVIDIA 경로를 찾을 수 없습니다: $NvidiaSiteDir"
}

& $ExePath
