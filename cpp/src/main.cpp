#include <exception>
#include <iostream>
#include <windows.h>

#include <opencv2/core/version.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <filesystem>

#include "BatchConfig.h"
#include "ImageLoader.h"
#include "ImagePreProcessor.h"
#include "DefectDetector.h"
#include "InspectionVisualizer.h"
#include "Inspection.h"
#include "BatchInspectionRunner.h"

int main()
{
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    std::cout << "Vision Inspection Start" << std::endl;
    std::cout << "OpenCV version:" << CV_VERSION << std::endl;

    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

    ImageLoader loader;
    ImagePreProcessor preProcessor;
    DefectDetector defectDetector;
    InspectionVisualizer visualizer;

    Inspection inspection(preProcessor, defectDetector);

    InspectionConfig inspectionConfig;
    RoiExtractor roiExtractor(inspectionConfig);

    BatchConfig batchConfig;
    batchConfig.inputDirectory =
        "K:/Project/AIAgent/Vision_Project/data/sample/by_label/1";
    batchConfig.outputDirectory =
        "K:/Project/AIAgent/Vision_Project/results/batch_test";

    BatchInspectionRunner batchRunner(loader, inspection, &visualizer, &roiExtractor);
    try
    {
        batchRunner.run(batchConfig, inspectionConfig);
    }
    catch (const std::exception& error)
    {
        std::cerr << "검사 중단: " << error.what() << std::endl;
        return 1;
    }

    return 0;
}
