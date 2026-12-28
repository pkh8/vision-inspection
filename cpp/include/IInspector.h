#pragma once

#include <opencv2/core.hpp>

#include "InspectionConfig.h"
#include "InspectionResult.h"

// 검사기 공통 인터페이스: 이미지를 받아 검사 결과를 돌려준다.
class IInspector
{
public:
    virtual ~IInspector() = default;

    virtual InspectionResult run(
        const cv::Mat& image,
        const InspectionConfig& config
    ) const = 0;
};
