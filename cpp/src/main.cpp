#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <windows.h>

#include <opencv2/core/version.hpp>
#include <opencv2/core/utils/logger.hpp>

#include "BatchInspectionRunner.h"
#include "ConfigLoader.h"
#include "DefectDetector.h"
#include "ImageLoader.h"
#include "ImagePreProcessor.h"
#include "Inspection.h"
#include "InspectionVisualizer.h"
#include "OnnxInspector.h"
#include "RoiExtractor.h"

int main()
{
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    std::cout << "Vision Inspection Start" << std::endl;
    std::cout << "OpenCV version:" << CV_VERSION << std::endl;

    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

    AppConfig defaults;
    defaults.batch.inputDirectory = resolveConfigPath("data/sample/by_label/1");
    defaults.batch.outputDirectory = resolveConfigPath("results/batch_test");
    defaults.onnx.modelPath =
        resolveConfigPath("models/defect_resnet18_480_4cls_2_exp_l4_sqrt_mcw6.onnx");

    const std::filesystem::path examplePath =
        resolveConfigPath("data/config/inspection.example.ini");
    const std::filesystem::path localPath =
        resolveConfigPath("data/config/inspection.local.ini");

    if (!ensureConfigFileExists(localPath, examplePath, defaults))
    {
        std::cerr << "설정 파일 생성에 실패했습니다: " << localPath.string() << std::endl;
    }

    AppConfig appConfig = defaults;
    if (loadAppConfigFromIni(localPath, appConfig))
    {
        std::cout << "설정 로드 완료: " << localPath.string() << std::endl;
    }
    else
    {
        std::cout << "기본 설정 사용 (INI 없음): " << localPath.string() << std::endl;
    }

    if (appConfig.batch.inputDirectory.empty())
    {
        appConfig.batch.inputDirectory = defaults.batch.inputDirectory;
    }
    if (appConfig.batch.outputDirectory.empty())
    {
        appConfig.batch.outputDirectory = defaults.batch.outputDirectory;
    }
    if (appConfig.onnx.modelPath.empty())
    {
        appConfig.onnx.modelPath = defaults.onnx.modelPath;
    }

    ImageLoader loader;
    ImagePreProcessor preProcessor;
    DefectDetector defectDetector;
    InspectionVisualizer visualizer;
    Inspection inspection(preProcessor, defectDetector);

    std::optional<OnnxInspector> onnxInspector;
    const IInspector* activeDlInspector = nullptr;
    if (appConfig.onnx.enabled)
    {
        onnxInspector.emplace(appConfig.onnx);
        if (onnxInspector->isLoaded())
        {
            std::cout << "ONNX 모델 로드 완료: " << appConfig.onnx.modelPath.string() << std::endl;
            activeDlInspector = &(*onnxInspector);
        }
        else
        {
            std::cout << "ONNX 모델 로드 실패 (기본 검사만 수행): "
                << appConfig.onnx.modelPath.string() << std::endl;
        }
    }

    RoiExtractor roiExtractor(appConfig.inspection);
    BatchInspectionRunner batchRunner(
        loader,
        inspection,
        &visualizer,
        &roiExtractor,
        activeDlInspector
    );

    try
    {
        batchRunner.run(appConfig.batch, appConfig.inspection);
    }
    catch (const std::exception& error)
    {
        std::cerr << "검사 중단: " << error.what() << std::endl;
        return 1;
    }

    return 0;
}
