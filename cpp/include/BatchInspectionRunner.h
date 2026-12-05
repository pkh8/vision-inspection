// BatchInspectionRunner.h
#pragma once

#include <filesystem>
#include <string>

#include "BatchConfig.h"
#include "ImageLoader.h"
#include "Inspection.h"
#include "InspectionConfig.h"
#include "InspectionVisualizer.h"
#include "RoiExtractor.h"

class BatchInspectionRunner
{
public:
    BatchInspectionRunner(
        ImageLoader& imageLoader,
        Inspection& inspection,
        const InspectionVisualizer* visualizer = nullptr,
        const RoiExtractor* roiExtractor = nullptr
    );

    void run(
        const BatchConfig& batchConfig,
        const InspectionConfig& inspectionConfig
    );

private:
    bool isImageFile(const std::filesystem::path& filePath) const;

    std::filesystem::path makeOutputPath(
        const std::filesystem::path& outputDirectory,
        const std::filesystem::path& inputFile,
        const std::string& suffix
    ) const;

    ImageLoader& imageLoader_;
    Inspection& inspection_;
    const InspectionVisualizer* visualizer_ = nullptr;
    const RoiExtractor* roiExtractor_ = nullptr;
};
