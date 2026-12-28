// Inspection.cpp
#include "Inspection.h"

// 전처리기와 결함 검출기 참조를 주입받아 검사 파이프라인 객체를 초기화한다.
Inspection::Inspection(
    ImagePreProcessor& preProcessor,
    DefectDetector& defectDetector
)
    : preProcessor_(preProcessor)
    , defectDetector_(defectDetector)
{
}

// 입력 영상에 대해 그레이스케일 변환 -> 이진화 -> 결함 후보 검출 순으로 검사를 실행한다.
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

    // 1. 그레이스케일 변환
    const cv::Mat grayImage = preProcessor_.toGray(image);
    if (grayImage.empty())
    {
        result.message = "그레이스케일 변환에 실패했습니다.";
        return result;
    }

    // 2. 임계값 및 모폴로지 기준 이진화 수행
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

    // 3. 결함 후보 영역 검출(설정값 config를 그대로 전달)
    InspectionResult detectionResult = defectDetector_.defect(binaryImage, config);
    if (!detectionResult.success)
    {
        return detectionResult;
    }

    // 후단 저장/시각화에서 참조할 수 있도록 이진 영상을 결과 구조체에 첨부
    detectionResult.binaryImage = binaryImage;
    return detectionResult;
}
