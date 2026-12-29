#include "OrtInspector.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <onnxruntime_cxx_api.h>

namespace
{
    // exp() 오버플로우를 막기 위해 최댓값을 뺀 뒤 softmax 계산
    std::vector<float> softmaxVec(const float* logits, size_t count)
    {
        if (count == 0)
        {
            return {};
        }

        const float maxVal = *std::max_element(logits, logits + count);
        std::vector<float> probs(count, 0.0f);
        double sumExp = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            const double val = std::exp(static_cast<double>(logits[i]) - static_cast<double>(maxVal));
            probs[i] = static_cast<float>(val);
            sumExp += val;
        }
        if (sumExp > 0.0)
        {
            for (float& p : probs)
            {
                p = static_cast<float>(p / sumExp);
            }
        }
        return probs;
    }
} // namespace

OrtInspector::OrtInspector(const OnnxConfig& config, bool useCuda)
    : config_(config)
    , useCuda_(useCuda)
{
    if (config_.modelPath.empty() || !std::filesystem::exists(config_.modelPath))
    {
        lastError_ = "ONNX 모델 파일을 찾을 수 없습니다.";
        return;
    }

    try
    {
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "VisionInspection");
        Ort::SessionOptions sessionOptions;
        // 상수 폴딩/연산자 융합 등 ORT 전체 그래프 최적화 활성화
        sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (useCuda_)
        {
            // CUDA 12 / cuDNN 9 DLL이 PATH에 있어야 정상 초기화됨 (run_ort_cuda.ps1 참고)
            OrtCUDAProviderOptions cudaOptions;
            cudaOptions.device_id = 0;
            sessionOptions.AppendExecutionProvider_CUDA(cudaOptions);
            activeProvider_ = "CUDA";
        }
        else
        {
            activeProvider_ = "CPU";
        }

        const std::wstring modelPathW = config_.modelPath.wstring();
        session_ = std::make_unique<Ort::Session>(*env_, modelPathW.c_str(), sessionOptions);
        loaded_ = true;
    }
    catch (const Ort::Exception& err)
    {
        lastError_ = err.what();
        activeProvider_ = "NONE";
        loaded_ = false;
    }
    catch (const std::exception& err)
    {
        lastError_ = err.what();
        activeProvider_ = "NONE";
        loaded_ = false;
    }
}

OrtInspector::~OrtInspector() = default;

bool OrtInspector::isLoaded() const
{
    return loaded_;
}

const std::string& OrtInspector::activeProvider() const
{
    return activeProvider_;
}

const std::string& OrtInspector::lastError() const
{
    return lastError_;
}

std::vector<float> OrtInspector::preprocessToNchw(const cv::Mat& image) const
{
    cv::Mat rgb;
    if (image.channels() == 1)
    {
        cv::cvtColor(image, rgb, cv::COLOR_GRAY2RGB);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, rgb, cv::COLOR_BGRA2RGB);
    }
    else
    {
        cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
    }

    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(config_.imageSize, config_.imageSize), 0.0, 0.0, cv::INTER_LINEAR);

    cv::Mat floatRgb;
    resized.convertTo(floatRgb, CV_32FC3, 1.0 / 255.0);

    std::vector<cv::Mat> channels(3);
    cv::split(floatRgb, channels);

    const size_t planeSize = static_cast<size_t>(config_.imageSize) * static_cast<size_t>(config_.imageSize);
    std::vector<float> tensor(3 * planeSize, 0.0f);

    // PyTorch 학습 기준(RGB, [0, 1], 채널별 mean/std 정규화)과 동일하게 맞추고 NCHW 평면 순서로 복사
    for (size_t c = 0; c < 3; ++c)
    {
        cv::Mat normalized = (channels[c] - config_.mean[c]) / config_.std[c];
        std::copy(
            normalized.ptr<float>(),
            normalized.ptr<float>() + planeSize,
            tensor.data() + c * planeSize
        );
    }
    return tensor;
}

int OrtInspector::mapIndexToLabel(int classIndex) const
{
    if (classIndex >= 0 && static_cast<size_t>(classIndex) < config_.indexToLabel.size())
    {
        return config_.indexToLabel[static_cast<size_t>(classIndex)];
    }
    return classIndex;
}

InspectionResult OrtInspector::run(
    const cv::Mat& image,
    const InspectionConfig& /*config*/
) const
{
    InspectionResult result;
    if (!loaded_ || !session_)
    {
        result.message = "ORT 모델이 로드되지 않았습니다.";
        return result;
    }
    if (image.empty())
    {
        result.message = "입력 이미지가 비어 있습니다.";
        return result;
    }

    const auto start = std::chrono::steady_clock::now();

    std::vector<float> inputData = preprocessToNchw(image);
    const std::array<int64_t, 4> inputShape = { 1, 3, config_.imageSize, config_.imageSize };

    // 별도 복사 없이 inputData 버퍼를 그대로 ORT 입력 텐서로 감쌈
    auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo,
        inputData.data(),
        inputData.size(),
        inputShape.data(),
        inputShape.size()
    );

    const char* inputNames[] = { config_.inputName.c_str() };
    const char* outputNames[] = { config_.outputName.c_str() };

    auto outputTensors = session_->Run(
        Ort::RunOptions{ nullptr },
        inputNames,
        &inputTensor,
        1,
        outputNames,
        1
    );

    const auto typeInfo = outputTensors.front().GetTensorTypeAndShapeInfo();
    const size_t elemCount = typeInfo.GetElementCount();
    const float* logits = outputTensors.front().GetTensorData<float>();
    const std::vector<float> probs = softmaxVec(logits, elemCount);

    const auto end = std::chrono::steady_clock::now();
    result.elapsedMs = std::chrono::duration<double, std::milli>(end - start).count();

    if (probs.empty())
    {
        result.message = "ORT 추론 출력이 비어 있습니다.";
        return result;
    }

    const auto maxIt = std::max_element(probs.begin(), probs.end());
    const int predIdx = static_cast<int>(std::distance(probs.begin(), maxIt));
    const double confidence = static_cast<double>(*maxIt);
    const int predLabel = mapIndexToLabel(predIdx);

    result.success = true;
    result.predictedLabel = predLabel;
    result.confidence = confidence;
    result.needsReview = confidence < config_.confidenceThreshold;
    result.defectCount = (predLabel == config_.normalLabel) ? 0 : 1;
    result.passed = (predLabel == config_.normalLabel) && !result.needsReview;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "ORT-" << activeProvider_
        << " label=" << predLabel
        << " conf=" << confidence
        << " (" << (result.needsReview ? "REVIEW" : "AUTO") << ")";
    result.message = oss.str();

    return result;
}
