#pragma once

#include <string>

struct InspectionConfig
{
    // 밝기 이진화 기준값
    double thresholdValue = 78.0;

    // 결함으로 인정할 최소 컨투어 면적
    double MinDefectArea = 50.0;

    // 모폴로지 커널 크기
    int morphologyKernelSize = 5;

    // 컨투어/경계 노이즈 필터 파라미터
    int minDefectSideLength = 10;
    int borderMargin = 10;
    int maxBorderLineThickness = 10;
    int rightIgnoreWidth = 10;

    // 스크래치 후보 추출 파라미터
    int scratchLineKernelLength = 15;
    int scratchMinLength = 18;
    double scratchMinAspectRatio = 1.0;
    double scratchMinArea = 10.0;

    // 후보 병합 및 중복 제거 파라미터
    int mergeGapPixels = 30;
    double overlapRatioThreshold = 0.3;

    // ROI 크롭 여백 비율
    double roiPaddingRatio = 0.1;

    // 최소 정사각 ROI 한 변 크기(px)
    int minRoiSide = 25;
    // 단일 ROI 박스가 과도하게 커지는 것을 막기 위한 최대 허용 폭/높이 비율(영상 크기 대비)
    double MaxRoiSizeRatio = 0.8;

    // 중간/결과 이미지 저장 여부 및 ROI 하위 폴더명
    bool saveVisualizedImage = true;
    std::string roiSubDirName = "train_rois";
};
