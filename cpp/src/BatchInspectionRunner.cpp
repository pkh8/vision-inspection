#include "BatchInspectionRunner.h"
#include "CsvUtil.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <opencv2/imgcodecs.hpp>

namespace
{
    std::string currentTimestamp()
    {
        const auto now = std::chrono::system_clock::now();
        const std::time_t nowTime = std::chrono::system_clock::to_time_t(now);
        std::tm localTm = {};
        localtime_s(&localTm, &nowTime);
        std::ostringstream oss;
        oss << std::put_time(&localTm, "%Y-%m-%d %H:%M:%S");
        return oss.str();
    }
} // namespace

// 외부에서 조립된 검사/시각화/ROI/ONNX 컴포넌트를 연결
BatchInspectionRunner::BatchInspectionRunner(
    ImageLoader& imageLoader,
    IInspector& inspector,
    const InspectionVisualizer* visualizer,
    const RoiExtractor* roiExtractor,
    const IInspector* dlInspector
)
    : imageLoader_(imageLoader)
    , inspector_(inspector)
    , visualizer_(visualizer)
    , roiExtractor_(roiExtractor)
    , dlInspector_(dlInspector)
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
    csvFile << "file_name,success,passed,defect_count,cv_ms,message,"
            << "dl_success,dl_label,dl_confidence,dl_review,dl_ms\n";

    // ROI 저장 폴더 준비
    const std::filesystem::path baseDir =
        inputDirectory.has_parent_path() ? inputDirectory.parent_path() : inputDirectory;
    const std::filesystem::path roiDir = baseDir / batchConfig.roiSubDirName;

    const auto batchStart = std::chrono::steady_clock::now();
    int totalCount = 0;
    int cvSuccessCount = 0;
    int dlSuccessCount = 0;
    int dlReviewCount = 0;
    int cvMissDlDefectCount = 0;
    int cvHitDlNormalCount = 0;
    double sumCvMs = 0.0;
    double sumDlMs = 0.0;

    // 대상 이미지 순회 처리
    for (const auto& entry : std::filesystem::directory_iterator(inputDirectory))
    {
        if (!entry.is_regular_file() || !isImageFile(entry.path()))
        {
            continue;
        }

        const std::filesystem::path& inputFile = entry.path();
        const std::string fileName = csv::toUtf8(inputFile.filename());

        // 한 파일의 오류가 배치 전체를 중단시키지 않도록 처리
        InspectionResult result;
        InspectionResult dlResult;
        try
        {
            result = processFile(inputFile, batchConfig, inspectionConfig, roiDir, &dlResult);
        }
        catch (const std::exception& error)
        {
            result = InspectionResult{};
            result.message = "처리 중 오류가 발생했습니다.";
            std::cerr << fileName << ": " << error.what() << std::endl;
        }

        csvFile << std::fixed << std::setprecision(4)
            << csv::escape(fileName) << ","
            << result.success << ","
            << result.passed << ","
            << result.defectCount << ","
            << result.elapsedMs << ","
            << csv::escape(result.message) << ","
            << dlResult.success << ","
            << dlResult.predictedLabel << ","
            << dlResult.confidence << ","
            << dlResult.needsReview << ","
            << dlResult.elapsedMs << "\n";

        ++totalCount;
        if (result.success)
        {
            ++cvSuccessCount;
            sumCvMs += result.elapsedMs;
        }
        if (dlInspector_ != nullptr && dlResult.success)
        {
            ++dlSuccessCount;
            sumDlMs += dlResult.elapsedMs;
            if (dlResult.needsReview) ++dlReviewCount;
            if (result.success)
            {
                if (result.defectCount == 0 && dlResult.defectCount > 0) ++cvMissDlDefectCount;
                if (result.defectCount > 0 && dlResult.defectCount == 0) ++cvHitDlNormalCount;
            }
        }

        std::cout << fileName
            << " | CV: " << result.defectCount << " (" << std::fixed << std::setprecision(1) << result.elapsedMs << "ms)";
        if (dlInspector_ != nullptr && dlResult.success)
        {
            std::cout << " | ONNX: label=" << dlResult.predictedLabel
                << " conf=" << std::setprecision(4) << dlResult.confidence
                << " (" << std::setprecision(1) << dlResult.elapsedMs << "ms)";
        }
        std::cout << std::endl;
    }

    const auto batchEnd = std::chrono::steady_clock::now();
    const double batchTotalSec = std::chrono::duration<double>(batchEnd - batchStart).count();

    std::ostringstream summaryStream;
    summaryStream << "=== 배치 요약 (" << currentTimestamp() << ") ===\n"
                  << "입력 폴더: " << inputDirectory.string() << "\n"
                  << "총 이미지: " << totalCount
                  << " (CV 성공: " << cvSuccessCount
                  << ", ONNX 성공: " << dlSuccessCount << ")\n"
                  << std::fixed << std::setprecision(2)
                  << "전체 소요 시간: " << batchTotalSec << "s\n";
    if (cvSuccessCount > 0)
    {
        const double avgCvMs = sumCvMs / cvSuccessCount;
        const double avgDlMs = (dlSuccessCount > 0) ? (sumDlMs / dlSuccessCount) : 0.0;
        const double avgTotalMs = avgCvMs + avgDlMs;
        const double estFps = (avgTotalMs > 0.0) ? (1000.0 / avgTotalMs) : 0.0;
        summaryStream << std::fixed << std::setprecision(1)
                      << "평균 처리 시간: CV " << avgCvMs << "ms";
        if (dlSuccessCount > 0)
        {
            summaryStream << " / ONNX " << avgDlMs << "ms (합계 " << avgTotalMs << "ms)";
        }
        summaryStream << " | 추정 FPS: " << estFps << "\n";
    }
    if (dlSuccessCount > 0)
    {
        summaryStream << "ONNX 재검토(REVIEW): " << dlReviewCount
                      << "건 | CV=0 & ONNX불량: " << cvMissDlDefectCount
                      << "건 | CV>0 & ONNX정상: " << cvHitDlNormalCount << "건\n";
    }

    const std::string summaryText = summaryStream.str();
    std::cout << "\n" << summaryText;

    const std::filesystem::path logPath = outputDirectory / "inspection.log";
    std::ofstream logFile(logPath.string(), std::ios::out | std::ios::app | std::ios::binary);
    if (logFile.is_open())
    {
        logFile << summaryText << "\n";
    }
    else
    {
        std::cerr << "로그 파일을 열 수 없습니다: " << logPath.string() << std::endl;
    }

    std::cout << "CSV 결과 저장 완료: " << summaryPath.string() << "\n"
              << "로그 저장 완료: " << logPath.string() << std::endl;
}

// 이미지 한 장의 검사와 산출물 저장
InspectionResult BatchInspectionRunner::processFile(
    const std::filesystem::path& inputFile,
    const BatchConfig& batchConfig,
    const InspectionConfig& inspectionConfig,
    const std::filesystem::path& roiDir,
    InspectionResult* outDlResult
)
{
    // 1. 이미지 로딩 (파일당 1회)
    const cv::Mat image = imageLoader_.load(inputFile.string());
    if (image.empty())
    {
        InspectionResult result;
        result.message = "이미지를 읽지 못했습니다.";
        return result;
    }

    // 2. 순수 영상 검사 수행 및 시간 측정
    const auto cvStart = std::chrono::steady_clock::now();
    InspectionResult result = inspector_.run(image, inspectionConfig);
    const auto cvEnd = std::chrono::steady_clock::now();
    result.elapsedMs = std::chrono::duration<double, std::milli>(cvEnd - cvStart).count();

    // 3. 선택적 ONNX 딥러닝 분류 검사 (동일 cv::Mat 공유)
    if (dlInspector_ != nullptr && outDlResult != nullptr)
    {
        *outDlResult = dlInspector_->run(image, inspectionConfig);
    }

    // 4. 이진화/결과 이미지 저장
    saveImages(image, inputFile, batchConfig, inspectionConfig, result);

    // 5. 결함 ROI 크롭 및 매니페스트 기록
    if (batchConfig.extractRoi && roiExtractor_ != nullptr && result.success && !result.defectRegions.empty())
    {
        const auto records = roiExtractor_->extractAndSave(
            image,
            inputFile,
            result.defectRegions,
            roiDir
        );
        roiExtractor_->appendManifest(roiDir / "roi_manifest.csv", records);
    }

    return result;
}

// 이진화 이미지와 시각화 결과 이미지 저장
void BatchInspectionRunner::saveImages(
    const cv::Mat& image,
    const std::filesystem::path& inputFile,
    const BatchConfig& batchConfig,
    const InspectionConfig& inspectionConfig,
    InspectionResult& result
) const
{
    const auto& outputDirectory = batchConfig.outputDirectory;

    if (result.success && batchConfig.saveBinaryImage && !result.binaryImage.empty())
    {
        const auto binaryPath = makeOutputPath(outputDirectory, inputFile, "_binary");
        if (!cv::imwrite(binaryPath.string(), result.binaryImage))
        {
            result.success = false;
            result.message = "이진화 이미지 저장에 실패했습니다.";
        }
    }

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
}
