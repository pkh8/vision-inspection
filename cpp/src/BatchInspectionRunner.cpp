#include "BatchInspectionRunner.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

// 외부에서 조립된 검사/시각화/ROI 컴포넌트를 연결
BatchInspectionRunner::BatchInspectionRunner(
    ImageLoader& imageLoader,
    Inspection& inspection,
    const InspectionVisualizer* visualizer,
    const RoiExtractor* roiExtractor
)
    : imageLoader_(imageLoader)
    , inspection_(inspection)
    , visualizer_(visualizer)
    , roiExtractor_(roiExtractor)
{
}

// 지원 대상 이미지 확장자 판별
bool BatchInspectionRunner::isImageFile(const std::filesystem::path& filePath) const
{
    if (!filePath.has_extension())
    {
        return false;
    }

    std::string extension = filePath.extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); }
    );

    return extension == ".jpg"
        || extension == ".jpeg"
        || extension == ".png"
        || extension == ".bmp";
}

// 출력 폴더 + 입력 파일명 + 접미사 조합
std::filesystem::path BatchInspectionRunner::makeOutputPath(
    const std::filesystem::path& outputDirectory,
    const std::filesystem::path& inputFile,
    const std::string& suffix
) const
{
    const std::string baseName = inputFile.stem().string();
    return outputDirectory / (baseName + suffix + ".jpg");
}

// 폴더 단위 배치 검사 실행 및 결과/ROI/CSV 저장 조율
void BatchInspectionRunner::run(
    const BatchConfig& batchConfig,
    const InspectionConfig& inspectionConfig
)
{
    const auto& inputDirectory = batchConfig.inputDirectory;
    const auto& outputDirectory = batchConfig.outputDirectory;

    // 입력 폴더 유효성 확인
    if (inputDirectory.empty()
        || !std::filesystem::exists(inputDirectory)
        || !std::filesystem::is_directory(inputDirectory))
    {
        std::cout << "입력 폴더를 찾을 수 없습니다: " << inputDirectory.string() << std::endl;
        return;
    }

    // 출력 폴더 생성 및 요약 CSV 헤더 초기화
    if (!outputDirectory.empty())
    {
        std::filesystem::create_directories(outputDirectory);
    }

    const std::filesystem::path summaryPath = outputDirectory / "summary.csv";
    std::ofstream csvFile(summaryPath.string(), std::ios::out | std::ios::binary);
    if (!csvFile.is_open())
    {
        std::cout << "CSV파일을 열 수 없습니다: " << summaryPath.string() << std::endl;
        return;
    }

    const unsigned char utf8Bom[] = { 0xEF, 0xBB, 0xBF };
    csvFile.write(reinterpret_cast<const char*>(utf8Bom), sizeof(utf8Bom));
    csvFile << "file_name,success,passed,defect_count,message\n";

    // ROI 저장 폴더 및 매니페스트 경로 준비
    const std::filesystem::path baseDir =
        inputDirectory.has_parent_path() ? inputDirectory.parent_path() : inputDirectory;
    const std::filesystem::path roiDir = baseDir / batchConfig.roiSubDirName;
    const std::filesystem::path manifestPath = roiDir / "roi_manifest.csv";

    // 대상 이미지 순회 처리
    for (const auto& entry : std::filesystem::directory_iterator(inputDirectory))
    {
        if (!entry.is_regular_file())
        {
            continue;
        }

        const std::filesystem::path& inputFile = entry.path();
        if (!isImageFile(inputFile))
        {
            continue;
        }

        // 1. 이미지 로딩 (파일당 1회)
        const cv::Mat image = imageLoader_.load(inputFile.string());
        if (image.empty())
        {
            csvFile << inputFile.filename().string() << ",0,0,0,이미지를 읽지 못했습니다.\n";
            std::cout << inputFile.filename().string()
                << ":이미지를 읽지 못했습니다./결함 개수:0"
                << std::endl;
            continue;
        }

        // 2. 순수 영상 검사 수행
        InspectionResult result = inspection_.run(image, inspectionConfig);

        // 3. 이진화 이미지 저장
        if (result.success && batchConfig.saveBinaryImage && !result.binaryImage.empty())
        {
            const auto binaryPath = makeOutputPath(outputDirectory, inputFile, "_binary");
            if (!cv::imwrite(binaryPath.string(), result.binaryImage))
            {
                result.success = false;
                result.message = "이진화 이미지 저장에 실패했습니다.";
            }
        }

        // 4. 시각화 결과 이미지 저장
        if (result.success && batchConfig.saveVisualizedImage && visualizer_ != nullptr)
        {
            const cv::Mat visualizedImage = visualizer_->drawResult(image, result, inspectionConfig);
            const auto resultPath = makeOutputPath(outputDirectory, inputFile, "_result");
            if (!cv::imwrite(resultPath.string(), visualizedImage))
            {
                result.success = false;
                result.message = "결과 이미지 저장에 실패했습니다.";
            }
        }

        // 5. 결함 ROI 크롭 및 매니페스트 기록
        if (batchConfig.extractRoi && roiExtractor_ != nullptr && result.success && !result.defectRegions.empty())
        {
            const auto records = roiExtractor_->extractAndSave(
                image,
                inputFile,
                result.defectRegions,
                roiDir
            );
            roiExtractor_->appendManifest(manifestPath, records);
        }

        // 6. 요약 CSV 및 콘솔 로그 기록
        csvFile << inputFile.filename().string() << ","
            << result.success << ","
            << result.passed << ","
            << result.defectCount << ","
            << result.message << "\n";

        std::cout << inputFile.filename().string()
            << ":" << result.message
            << "/결함 개수:" << result.defectCount
            << std::endl;
    }

    std::cout << "CSV 결과 저장 완료: " << summaryPath.string() << std::endl;
}
