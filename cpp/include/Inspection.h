// Inspection.h
#pragma once

#include <opencv2/core.hpp>

#include "DefectDetector.h"
#include "IInspector.h"
#include "ImagePreProcessor.h"
#include "InspectionConfig.h"
#include "InspectionResult.h"

class Inspection : public IInspector
{
public:
    Inspection(
        ImagePreProcessor& preProcessor,
        DefectDetector& defectDetector
    );

    InspectionResult run(
        const cv::Mat& image,
        const InspectionConfig& config
    ) const override;

private:
    ImagePreProcessor& preProcessor_;
    DefectDetector& defectDetector_;
};
