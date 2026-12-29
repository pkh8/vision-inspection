#include "OnnxInspector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace
{
    // exp() 오버플로우를 막기 위해 최댓값을 뺀 뒤 softmax 계산
    std::vector<float> softmax(const cv::Mat& logits)
    {
        const cv::Mat flat = logits.reshape(1, 1);
        cv::Mat floatRow;
        flat.convertTo(floatRow, CV_32F);

        double maxVal = 0.0;
        cv::minMaxLoc(floatRow, nullptr, &maxVal);

        std::vector<float> probs(static_cast<size_t>(floatRow.cols), 0.0f);
        double sumExp = 0.0;
        for (int i = 0; i < floatRow.cols; ++i)
        {
            const double val = std::exp(static_cast<double>(floatRow.at<float>(0, i)) - maxVal);
            probs[static_cast<size_t>(i)] = static_cast<float>(val);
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

OnnxInspector::OnnxInspector(const OnnxConfig& config)
    : config_(config)
{
    if (config_.modelPath.empty() || !std::filesystem::exists(config_.modelPath))
    {
        return;
    }

    try
    {
        net_ = cv::dnn::readNetFromONNX(config_.modelPath.string());
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        loaded_ = !net_.empty();
    }
    catch (const cv::Exception&)
    {
        loaded_ = false;
    }
}

bool OnnxInspector::isLoaded() const
{
    return loaded_;
}

cv::Mat OnnxInspector::preprocess(const cv::Mat& image) const
{
    // OpenCV 기본은 BGR이므로 PyTorch 학습 기준(RGB)에 맞춰 채널 순서 변환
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

    // blobFromImage는 채널별 std 나눗셈을 지원하지 않으므로 직접 (x - mean) / std 계산 후 NCHW로 복사
    std::vector<cv::Mat> channels(3);
    cv::split(floatRgb, channels);
    for (int c = 0; c < 3; ++c)
    {
        channels[static_cast<size_t>(c)] =
            (channels[static_cast<size_t>(c)] - config_.mean[static_cast<size_t>(c)]) /
            config_.std[static_cast<size_t>(c)];
    }

    const int h = config_.imageSize;
    const int w = config_.imageSize;
    const int sizes[] = { 1, 3, h, w };
    cv::Mat blob(4, sizes, CV_32F);

    for (int c = 0; c < 3; ++c)
    {
        cv::Mat plane(h, w, CV_32F, blob.ptr<float>(0, c));
        channels[static_cast<size_t>(c)].copyTo(plane);
    }
    return blob;
}

int OnnxInspector::mapIndexToLabel(int classIndex) const
{
    if (classIndex >= 0 && static_cast<size_t>(classIndex) < config_.indexToLabel.size())
    {
        return config_.indexToLabel[static_cast<size_t>(classIndex)];
    }
    return classIndex;
}

InspectionResult OnnxInspector::run(
    const cv::Mat& image,
    const InspectionConfig& /*config*/
) const
{
    InspectionResult result;

    if (!loaded_)
    {
        result.message = "ONNX 모델이 로드되지 않았습니다.";
        return result;
    }

    if (image.empty())
    {
        result.message = "입력 이미지가 비어 있습니다.";
        return result;
    }

    const auto start = std::chrono::steady_clock::now();

    const cv::Mat blob = preprocess(image);
    net_.setInput(blob, config_.inputName);
    const cv::Mat logits = config_.outputName.empty()
        ? net_.forward()
        : net_.forward(config_.outputName);
    const std::vector<float> probs = softmax(logits);

    const auto end = std::chrono::steady_clock::now();
    result.elapsedMs = std::chrono::duration<double, std::milli>(end - start).count();

    if (probs.empty())
    {
        result.message = "ONNX 추론 출력이 비어 있습니다.";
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
        << "ONNX label=" << predLabel
        << " conf=" << confidence
        << " (" << (result.needsReview ? "REVIEW" : "AUTO") << ")";
    result.message = oss.str();

    return result;
}
