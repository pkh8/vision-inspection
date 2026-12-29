#include "ConfigLoader.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <windows.h>

namespace
{
    std::string trim(std::string s)
    {
        auto notSpace = [](unsigned char c) { return !std::isspace(c); };
        s.erase(s.begin(), std::find_if(s.begin(), s.end(), notSpace));
        s.erase(std::find_if(s.rbegin(), s.rend(), notSpace).base(), s.end());
        return s;
    }

    std::string stripQuotes(std::string s)
    {
        if (s.size() >= 2 && s.front() == '"' && s.back() == '"')
        {
            return s.substr(1, s.size() - 2);
        }
        return s;
    }

    bool tryParseInt(const std::string& text, int& outVal)
    {
        char* end = nullptr;
        const long parsed = std::strtol(text.c_str(), &end, 10);
        if (end == text.c_str() || *end != '\0')
        {
            return false;
        }
        outVal = static_cast<int>(parsed);
        return true;
    }

    bool tryParseDouble(const std::string& text, double& outVal)
    {
        char* end = nullptr;
        const double parsed = std::strtod(text.c_str(), &end);
        if (end == text.c_str() || *end != '\0')
        {
            return false;
        }
        outVal = parsed;
        return true;
    }

    bool tryParseFloatArray3(const std::string& text, std::array<float, 3>& outArr)
    {
        std::array<float, 3> temp = {};
        std::stringstream ss(text);
        std::string token;
        for (int i = 0; i < 3; ++i)
        {
            if (!std::getline(ss, token, ','))
            {
                return false;
            }
            double val = 0.0;
            if (!tryParseDouble(trim(token), val))
            {
                return false;
            }
            temp[static_cast<size_t>(i)] = static_cast<float>(val);
        }
        if (std::getline(ss, token, ','))
        {
            return false;
        }
        outArr = temp;
        return true;
    }

    bool tryParseIntList(const std::string& text, std::vector<int>& outList)
    {
        std::vector<int> temp;
        std::stringstream ss(text);
        std::string token;
        while (std::getline(ss, token, ','))
        {
            const std::string cleaned = trim(token);
            if (cleaned.empty())
            {
                return false;
            }
            int val = 0;
            if (!tryParseInt(cleaned, val))
            {
                return false;
            }
            temp.push_back(val);
        }
        if (temp.empty())
        {
            return false;
        }
        outList = std::move(temp);
        return true;
    }

    std::string formatFloatArray3(const std::array<float, 3>& arr)
    {
        std::ostringstream oss;
        oss << arr[0] << "," << arr[1] << "," << arr[2];
        return oss.str();
    }

    std::string formatIntList(const std::vector<int>& list)
    {
        std::ostringstream oss;
        for (size_t i = 0; i < list.size(); ++i)
        {
            if (i > 0) oss << ",";
            oss << list[i];
        }
        return oss.str();
    }

    std::filesystem::path getExeDirectory()
    {
        wchar_t buffer[MAX_PATH] = {};
        const DWORD len = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
        if (len == 0 || len == MAX_PATH)
        {
            return {};
        }
        return std::filesystem::path(buffer).parent_path();
    }
} // namespace


std::filesystem::path resolveConfigPath(const std::filesystem::path& relativePath)
{
    if (relativePath.is_absolute())
    {
        return relativePath;
    }

    if (std::filesystem::exists(relativePath))
    {
        return relativePath;
    }

    const std::filesystem::path exeDir = getExeDirectory();
    if (!exeDir.empty())
    {
        const std::filesystem::path candidates[] = {
            exeDir / relativePath,
            exeDir / ".." / ".." / ".." / relativePath,          // Vision_Project 기준
            exeDir / ".." / ".." / ".." / "data" / "config" / relativePath.filename()
        };
        for (const auto& candidate : candidates)
        {
            if (std::filesystem::exists(candidate))
            {
                return std::filesystem::weakly_canonical(candidate);
            }
        }
    }

    const std::filesystem::path projectRoot = exeDir.empty()
        ? std::filesystem::path("..")
        : (exeDir / ".." / ".." / "..");
    return std::filesystem::weakly_canonical(projectRoot / relativePath);
}


bool loadAppConfigFromIni(const std::filesystem::path& path, AppConfig& outConfig)
{
    std::ifstream ifs(path);
    if (!ifs.is_open())
    {
        return false;
    }

    std::string line;
    while (std::getline(ifs, line))
    {
        const auto commentPos = line.find_first_of("#;");
        if (commentPos != std::string::npos)
        {
            line = line.substr(0, commentPos);
        }
        line = trim(line);
        if (line.empty() || line.front() == '[')
        {
            continue;
        }

        const auto eqPos = line.find('=');
        if (eqPos == std::string::npos)
        {
            continue;
        }

        const std::string key = trim(line.substr(0, eqPos));
        const std::string val = trim(line.substr(eqPos + 1));

        int intVal = 0;
        double doubleVal = 0.0;

        if (key == "inputDirectory") outConfig.batch.inputDirectory = stripQuotes(val);
        else if (key == "outputDirectory") outConfig.batch.outputDirectory = stripQuotes(val);
        else if (key == "onnxEnabled" && tryParseInt(val, intVal)) outConfig.onnx.enabled = (intVal != 0);
        else if (key == "onnxBackend") outConfig.onnx.backend = stripQuotes(val);
        else if (key == "onnxModelPath") outConfig.onnx.modelPath = stripQuotes(val);
        else if (key == "onnxInputName") outConfig.onnx.inputName = stripQuotes(val);
        else if (key == "onnxOutputName") outConfig.onnx.outputName = stripQuotes(val);
        else if (key == "onnxImageSize" && tryParseInt(val, intVal)) outConfig.onnx.imageSize = intVal;
        else if (key == "onnxMean") tryParseFloatArray3(stripQuotes(val), outConfig.onnx.mean);
        else if (key == "onnxStd") tryParseFloatArray3(stripQuotes(val), outConfig.onnx.std);
        else if (key == "onnxConfidenceThreshold" && tryParseDouble(val, doubleVal)) outConfig.onnx.confidenceThreshold = doubleVal;
        else if (key == "onnxNormalLabel" && tryParseInt(val, intVal)) outConfig.onnx.normalLabel = intVal;
        else if (key == "onnxIndexToLabel") tryParseIntList(stripQuotes(val), outConfig.onnx.indexToLabel);
        else if (key == "thresholdValue" && tryParseDouble(val, doubleVal)) outConfig.inspection.thresholdValue = doubleVal;
        else if (key == "minDefectArea" && tryParseDouble(val, doubleVal)) outConfig.inspection.MinDefectArea = doubleVal;
        else if (key == "morphologyKernelSize" && tryParseInt(val, intVal)) outConfig.inspection.morphologyKernelSize = intVal;
        else if (key == "minDefectSideLength" && tryParseInt(val, intVal)) outConfig.inspection.minDefectSideLength = intVal;
        else if (key == "borderMargin" && tryParseInt(val, intVal)) outConfig.inspection.borderMargin = intVal;
        else if (key == "maxBorderLineThickness" && tryParseInt(val, intVal)) outConfig.inspection.maxBorderLineThickness = intVal;
        else if (key == "rightIgnoreWidth" && tryParseInt(val, intVal)) outConfig.inspection.rightIgnoreWidth = intVal;
        else if (key == "scratchLineKernelLength" && tryParseInt(val, intVal)) outConfig.inspection.scratchLineKernelLength = intVal;
        else if (key == "scratchMinLength" && tryParseInt(val, intVal)) outConfig.inspection.scratchMinLength = intVal;
        else if (key == "scratchMinAspectRatio" && tryParseDouble(val, doubleVal)) outConfig.inspection.scratchMinAspectRatio = doubleVal;
        else if (key == "scratchMinArea" && tryParseDouble(val, doubleVal)) outConfig.inspection.scratchMinArea = doubleVal;
        else if (key == "mergeGapPixels" && tryParseInt(val, intVal)) outConfig.inspection.mergeGapPixels = intVal;
        else if (key == "overlapRatioThreshold" && tryParseDouble(val, doubleVal)) outConfig.inspection.overlapRatioThreshold = doubleVal;
        else if (key == "roiPaddingRatio" && tryParseDouble(val, doubleVal)) outConfig.inspection.roiPaddingRatio = doubleVal;
        else if (key == "minRoiSide" && tryParseInt(val, intVal)) outConfig.inspection.minRoiSide = intVal;
        else if (key == "maxRoiSizeRatio" && tryParseDouble(val, doubleVal)) outConfig.inspection.MaxRoiSizeRatio = doubleVal;
    }

    return true;
}


bool ensureConfigFileExists(
    const std::filesystem::path& targetPath,
    const std::filesystem::path& fallbackTemplatePath,
    const AppConfig& defaults)
{
    if (std::filesystem::exists(targetPath))
    {
        return true;
    }

    if (targetPath.has_parent_path())
    {
        std::filesystem::create_directories(targetPath.parent_path());
    }

    if (!fallbackTemplatePath.empty() && std::filesystem::exists(fallbackTemplatePath))
    {
        std::filesystem::copy_file(
            fallbackTemplatePath,
            targetPath,
            std::filesystem::copy_options::overwrite_existing);
        return true;
    }

    std::ofstream ofs(targetPath, std::ios::out | std::ios::binary);
    if (!ofs.is_open())
    {
        return false;
    }

    ofs << "[batch]\n"
        << "inputDirectory = " << defaults.batch.inputDirectory.string() << "\n"
        << "outputDirectory = " << defaults.batch.outputDirectory.string() << "\n\n"
        << "[inspection]\n"
        << "thresholdValue = " << defaults.inspection.thresholdValue << "\n"
        << "minDefectArea = " << defaults.inspection.MinDefectArea << "\n"
        << "morphologyKernelSize = " << defaults.inspection.morphologyKernelSize << "\n"
        << "minDefectSideLength = " << defaults.inspection.minDefectSideLength << "\n"
        << "borderMargin = " << defaults.inspection.borderMargin << "\n"
        << "maxBorderLineThickness = " << defaults.inspection.maxBorderLineThickness << "\n"
        << "rightIgnoreWidth = " << defaults.inspection.rightIgnoreWidth << "\n"
        << "scratchLineKernelLength = " << defaults.inspection.scratchLineKernelLength << "\n"
        << "scratchMinLength = " << defaults.inspection.scratchMinLength << "\n"
        << "scratchMinAspectRatio = " << defaults.inspection.scratchMinAspectRatio << "\n"
        << "scratchMinArea = " << defaults.inspection.scratchMinArea << "\n"
        << "mergeGapPixels = " << defaults.inspection.mergeGapPixels << "\n"
        << "overlapRatioThreshold = " << defaults.inspection.overlapRatioThreshold << "\n"
        << "roiPaddingRatio = " << defaults.inspection.roiPaddingRatio << "\n"
        << "minRoiSide = " << defaults.inspection.minRoiSide << "\n"
        << "maxRoiSizeRatio = " << defaults.inspection.MaxRoiSizeRatio << "\n\n"
        << "[onnx]\n"
        << "onnxEnabled = " << (defaults.onnx.enabled ? 1 : 0) << "\n"
        << "onnxBackend = " << defaults.onnx.backend << "\n"
        << "onnxModelPath = " << defaults.onnx.modelPath.string() << "\n"
        << "onnxInputName = " << defaults.onnx.inputName << "\n"
        << "onnxOutputName = " << defaults.onnx.outputName << "\n"
        << "onnxImageSize = " << defaults.onnx.imageSize << "\n"
        << "onnxMean = " << formatFloatArray3(defaults.onnx.mean) << "\n"
        << "onnxStd = " << formatFloatArray3(defaults.onnx.std) << "\n"
        << "onnxConfidenceThreshold = " << defaults.onnx.confidenceThreshold << "\n"
        << "onnxNormalLabel = " << defaults.onnx.normalLabel << "\n"
        << "onnxIndexToLabel = " << formatIntList(defaults.onnx.indexToLabel) << "\n";

    return true;
}
