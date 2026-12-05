#pragma once

#include <filesystem>
#include <string>

struct BatchConfig
{
    std::filesystem::path inputDirectory;
    std::filesystem::path outputDirectory;
    std::string roiSubDirName = "train_rois";

    bool saveBinaryImage = true;
    bool saveVisualizedImage = true;
    bool extractRoi = true;
};
