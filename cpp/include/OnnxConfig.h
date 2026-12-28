#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>

struct OnnxConfig
{
    bool enabled = true;
    std::filesystem::path modelPath;
    std::string inputName = "input";
    std::string outputName = "logits";
    int imageSize = 480;
    std::array<float, 3> mean = { 0.485f, 0.456f, 0.406f };
    std::array<float, 3> std = { 0.229f, 0.224f, 0.225f };
    double confidenceThreshold = 0.82;
    int normalLabel = 6;
    std::vector<int> indexToLabel = { 1, 3, 4, 6 };
};
