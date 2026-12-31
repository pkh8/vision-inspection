#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#ifdef _WIN32
#include <Windows.h>
#endif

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

#if defined(VISION_HAS_ONNXRUNTIME) && defined(_WIN32)
static void AddPathDirsToDllSearch(const wchar_t* envVarName)
{
    const DWORD needed = GetEnvironmentVariableW(envVarName, nullptr, 0);
    if (needed == 0)
    {
        return;
    }

    std::wstring buf(needed, L'\0');
    const DWORD written = GetEnvironmentVariableW(envVarName, buf.data(), needed);
    if (written == 0)
    {
        return;
    }
    buf.resize(written);

    std::wstringstream ss(buf);
    std::wstring token;
    while (std::getline(ss, token, L';'))
    {
        if (token.empty())
        {
            continue;
        }
        if (token.find(L"nvidia") != std::wstring::npos ||
            token.find(L"CUDA") != std::wstring::npos ||
            token.find(L"cuda") != std::wstring::npos)
        {
            if (std::filesystem::exists(token))
            {
                AddDllDirectory(token.c_str());
            }
        }
    }
}

static void PreloadLocalOrtDll(bool requireCudaDirs)
{
    static bool initialized = false;
    if (initialized)
    {
        return;
    }
    initialized = true;

    SetDefaultDllDirectories(
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);

    wchar_t exePath[MAX_PATH]{};
    if (GetModuleFileNameW(nullptr, exePath, MAX_PATH) == 0)
    {
        return;
    }

    const auto exeDir = std::filesystem::path(exePath).parent_path();
    AddDllDirectory(exeDir.c_str());

    if (requireCudaDirs)
    {
        AddPathDirsToDllSearch(L"PATH");
    }

    const auto dllPath = exeDir / L"onnxruntime.dll";
    if (!LoadLibraryExW(dllPath.c_str(), nullptr, LOAD_LIBRARY_SEARCH_USER_DIRS))
    {
        std::cerr << "경고: 로컬 onnxruntime.dll 선로드 실패 (err=" << GetLastError() << "): "
            << dllPath.string() << std::endl;
    }
}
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
#ifdef _WIN32
            PreloadLocalOrtDll(useCuda);
#endif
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
