// Inspection.cpp
#include "Inspection.h"

Inspection::Inspection(
    ImagePreProcessor& preProcessor,
    DefectDetector& defectDetector
)
    : preProcessor_(preProcessor)
    , defectDetector_(defectDetector)
{
}

InspectionResult Inspection::run(
    const cv::Mat& image,
    const InspectionConfig& config
) const
{
    InspectionResult result;

    if (image.empty())
    {
        result.message = "입력 이미지가 비어 있습니다.";
        return result;
    }

    const cv::Mat grayImage = preProcessor_.toGray(image);
    if (grayImage.empty())
    {
        result.message = "그레이스케일 변환에 실패했습니다.";
        return result;
    }

    const cv::Mat binaryImage = preProcessor_.threshold(
        grayImage,
        config.thresholdValue,
        config.morphologyKernelSize
    );
    if (binaryImage.empty())
    {
        result.message = "이진화에 실패했습니다.";
        return result;
    }

    InspectionResult detectionResult = defectDetector_.defect(binaryImage, config.MinDefectArea);
    if (!detectionResult.success)
    {
        return detectionResult;
    }

    detectionResult.binaryImage = binaryImage;
    return detectionResult;
}
