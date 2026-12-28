#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

struct InspectionResult
{
    bool success = false;
    bool passed = false;
    int defectCount = 0;
    std::vector<cv::Rect> defectRegions;
    cv::Mat binaryImage;
    std::string message;

    // 분류 모델(ONNX) 및 처리 시간 결과 (기본 검사에서는 기본값 유지)
    int predictedLabel = -1;
    double confidence = 0.0;
    bool needsReview = false;
    double elapsedMs = 0.0;
};
