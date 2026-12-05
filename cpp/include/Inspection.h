// Inspection.h
#pragma once

#include <opencv2/core.hpp>

#include "DefectDetector.h"
#include "ImagePreProcessor.h"
#include "InspectionConfig.h"
#include "InspectionResult.h"

class Inspection
{
public:
    Inspection(
        ImagePreProcessor& preProcessor,
        DefectDetector& defectDetector
    );

    InspectionResult run(
        const cv::Mat& image,
        const InspectionConfig& config
    ) const;

private:
    ImagePreProcessor& preProcessor_;
    DefectDetector& defectDetector_;
};
