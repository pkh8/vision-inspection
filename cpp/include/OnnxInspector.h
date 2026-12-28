#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include "IInspector.h"
#include "OnnxConfig.h"

// OpenCV DNN으로 ONNX 분류 모델을 실행하는 IInspector 구현체
class OnnxInspector : public IInspector
{
public:
    explicit OnnxInspector(const OnnxConfig& config);

    bool isLoaded() const;

    InspectionResult run(
        const cv::Mat& image,
        const InspectionConfig& config
    ) const override;

private:
    cv::Mat preprocess(const cv::Mat& image) const;
    int mapIndexToLabel(int classIndex) const;

    OnnxConfig config_;
    mutable cv::dnn::Net net_;
    bool loaded_ = false;
};
