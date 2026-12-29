#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "IInspector.h"
#include "OnnxConfig.h"

namespace Ort
{
    struct Env;
    struct Session;
}

// ONNX Runtime(CPU 또는 CUDA)으로 ONNX 분류 모델을 실행하는 IInspector 구현체.
// OnnxInspector(OpenCV DNN CPU)와 동일한 인터페이스를 쓰므로 BatchInspectionRunner 수정 없이 교체 가능.
class OrtInspector : public IInspector
{
public:
    // useCuda=true면 CUDAExecutionProvider(device 0), false면 기본 CPU ExecutionProvider 사용
    OrtInspector(const OnnxConfig& config, bool useCuda);
    ~OrtInspector() override;

    OrtInspector(const OrtInspector&) = delete;
    OrtInspector& operator=(const OrtInspector&) = delete;

    bool isLoaded() const;
    const std::string& activeProvider() const;
    const std::string& lastError() const;

    InspectionResult run(
        const cv::Mat& image,
        const InspectionConfig& config
    ) const override;

private:
    // OpenCV Mat(BGR/Gray) -> PyTorch 입력 계약에 맞춘 정규화 NCHW float 버퍼 변환
    std::vector<float> preprocessToNchw(const cv::Mat& image) const;
    int mapIndexToLabel(int classIndex) const;

    OnnxConfig config_;
    bool useCuda_ = false;
    bool loaded_ = false;
    std::string activeProvider_ = "NONE";
    std::string lastError_;

    std::unique_ptr<Ort::Env> env_;
    // IInspector::run()의 const 시그니처를 유지하면서 추론 세션을 호출하기 위해 mutable 사용
    mutable std::unique_ptr<Ort::Session> session_;
};
