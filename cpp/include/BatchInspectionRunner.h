// BatchInspectionRunner.h
#pragma once

#include <filesystem>
#include <string>

#include "BatchConfig.h"
#include "ImageLoader.h"
#include "IInspector.h"
#include "InspectionConfig.h"
#include "InspectionVisualizer.h"
#include "RoiExtractor.h"

class BatchInspectionRunner
{
public:
    BatchInspectionRunner(
        ImageLoader& imageLoader,
        IInspector& inspector,
        const InspectionVisualizer* visualizer = nullptr,
        const RoiExtractor* roiExtractor = nullptr,
        const IInspector* dlInspector = nullptr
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

    // 한 장 처리: 로딩 -> 기본 검사 -> (선택) ONNX 검사 -> 이미지 저장 -> ROI 저장
    InspectionResult processFile(
        const std::filesystem::path& inputFile,
        const BatchConfig& batchConfig,
        const InspectionConfig& inspectionConfig,
        const std::filesystem::path& roiDir,
        InspectionResult* outDlResult = nullptr
    );

    // 이진화/결과 이미지 저장. 실패하면 result에 반영
    void saveImages(
        const cv::Mat& image,
        const std::filesystem::path& inputFile,
        const BatchConfig& batchConfig,
        const InspectionConfig& inspectionConfig,
        InspectionResult& result
    ) const;

    ImageLoader& imageLoader_;
    IInspector& inspector_;
    const InspectionVisualizer* visualizer_ = nullptr;
    const RoiExtractor* roiExtractor_ = nullptr;
    const IInspector* dlInspector_ = nullptr;
};
