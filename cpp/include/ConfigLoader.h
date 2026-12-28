#pragma once

#include <filesystem>
#include "BatchConfig.h"
#include "InspectionConfig.h"

struct AppConfig
{
    BatchConfig batch;
    InspectionConfig inspection;
};

bool loadAppConfigFromIni(const std::filesystem::path& path, AppConfig& outConfig);
std::filesystem::path resolveConfigPath(const std::filesystem::path& relativePath);
bool ensureConfigFileExists(
    const std::filesystem::path& targetPath,
    const std::filesystem::path& fallbackTemplatePath,
    const AppConfig& defaults);
