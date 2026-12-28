// DefectDetector.h
#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include "InspectionConfig.h"
#include "InspectionResult.h"

// 이진 영상 기반 결함 후보 영역 검출 클래스
class DefectDetector
{
public:
    // 입력 이진 영상과 최소 면적 기준으로 결함 후보 영역을 검출한다. (기본 설정 사용)
    InspectionResult defect(const cv::Mat& binaryImage, double minArea) const;

    // 입력 이진 영상과 검사 설정(InspectionConfig) 기준으로 결함 후보 영역을 검출한다.
    InspectionResult defect(const cv::Mat& binaryImage, const InspectionConfig& config) const;

private:
    // 1단계: 노이즈 억제를 위한 모폴로지 전처리 수행
    cv::Mat preprocess(const cv::Mat& binaryImage, int morphologyKernelSize) const;

    // 2단계: 전처리 영상 기반 윤곽선 후보와 스크래치 입력 기준 선형 후보를 함께 추출
    std::vector<cv::Rect> extractCandidates(
        const cv::Mat& preprocessed,
        const cv::Mat& scratchSource,
        double minArea,
        const InspectionConfig& config) const;

    // 3단계: 후처리(인접 박스 병합, 패딩/경계 클리핑, 중복 제거 등)로 최종 ROI 확정
    std::vector<cv::Rect> finalizeRegions(
        const std::vector<cv::Rect>& candidates,
        const cv::Size& imageSize,
        const InspectionConfig& config) const;
};
