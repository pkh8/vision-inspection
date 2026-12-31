param(
    [string]$Config = "Release",
    [string]$NvidiaRoot = "$env:USERPROFILE\anaconda3\envs\vision_ai\Lib\site-packages\nvidia"
)

$exePath = Join-Path $PSScriptRoot "build\$Config\VisionInspection.exe"
if (-not (Test-Path $exePath)) {
    throw "실행 파일을 찾을 수 없습니다: $exePath"
}

$cudaBins = @()
if (Test-Path $NvidiaRoot) {
    $cudaBins = Get-ChildItem $NvidiaRoot -Directory |
        ForEach-Object { Join-Path $_.FullName "bin" } |
        Where-Object { Test-Path $_ }
}

if ($cudaBins.Count -gt 0) {
    $env:PATH = (($cudaBins -join ";") + ";" + $env:PATH)
}

& $exePath