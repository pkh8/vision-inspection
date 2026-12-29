#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>

// ONNX 분류 모델 추론에 필요한 설정 모음 (INI [onnx] 섹션과 1:1 매핑)
struct OnnxConfig
{
    bool enabled = true;

    // 추론 백엔드 선택: opencv_cpu | ort_cpu | ort_cuda
    std::string backend = "opencv_cpu";

    // .onnx 모델 파일 경로 및 입출력 텐서 이름 (export_onnx.py 메타데이터와 일치해야 함)
    std::filesystem::path modelPath;
    std::string inputName = "input";
    std::string outputName = "logits";

    // 모델 입력 리사이즈 크기 및 ImageNet 정규화 기준값 (RGB 채널 순서)
    int imageSize = 480;
    std::array<float, 3> mean = { 0.485f, 0.456f, 0.406f };
    std::array<float, 3> std = { 0.229f, 0.224f, 0.225f };

    // confidence가 이 값 미만이면 재검토(REVIEW)로 분류
    double confidenceThreshold = 0.82;

    // 정상으로 간주할 원본 라벨 번호 및 모델 출력 인덱스(0..N-1) -> 원본 라벨 매핑
    int normalLabel = 6;
    std::vector<int> indexToLabel = { 1, 3, 4, 6 };
};
