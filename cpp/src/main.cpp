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
#ifdef VISION_HAS_ONNXRUNTIME
#include "OrtInspector.h"
#endif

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

    // onnxEnabled=1일 때만 모델이 로드되도록 std::optional로 지연 초기화.
    // INI의 onnxBackend 값에 따라 OpenCV DNN(CPU) / ONNX Runtime(CPU) / ONNX Runtime(CUDA)을 선택한다.
    std::optional<OnnxInspector> onnxInspector;
#ifdef VISION_HAS_ONNXRUNTIME
    std::optional<OrtInspector> ortInspector;
#endif
    const IInspector* activeDlInspector = nullptr;
    if (appConfig.onnx.enabled)
    {
        const std::string& backend = appConfig.onnx.backend;
        if (backend == "ort_cuda" || backend == "ort_cpu")
        {
#ifdef VISION_HAS_ONNXRUNTIME
            const bool useCuda = (backend == "ort_cuda");
            ortInspector.emplace(appConfig.onnx, useCuda);
            if (ortInspector->isLoaded())
            {
                std::cout << "ONNX Runtime 로드 완료 (" << ortInspector->activeProvider()
                    << "): " << appConfig.onnx.modelPath.string() << std::endl;
                activeDlInspector = &(*ortInspector);
            }
            else
            {
                std::cout << "ONNX Runtime 로드 실패 (" << backend << "): "
                    << ortInspector->lastError() << " (기본 검사만 수행)" << std::endl;
            }
#else
            std::cout << "이 빌드는 ONNX Runtime 미포함입니다. OpenCV DNN(CPU)으로 실행합니다." << std::endl;
            onnxInspector.emplace(appConfig.onnx);
            if (onnxInspector->isLoaded())
            {
                std::cout << "ONNX 모델 로드 완료 (OpenCV DNN CPU): " << appConfig.onnx.modelPath.string() << std::endl;
                activeDlInspector = &(*onnxInspector);
            }
#endif
        }
        else
        {
            onnxInspector.emplace(appConfig.onnx);
            if (onnxInspector->isLoaded())
            {
                std::cout << "ONNX 모델 로드 완료 (OpenCV DNN CPU): " << appConfig.onnx.modelPath.string() << std::endl;
                activeDlInspector = &(*onnxInspector);
            }
            else
            {
                std::cout << "ONNX 모델 로드 실패 (기본 검사만 수행): "
                    << appConfig.onnx.modelPath.string() << std::endl;
            }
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
