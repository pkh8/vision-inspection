// DefectDetector.cpp
#include "DefectDetector.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace
{
    // DefectDetector 단계에서 추가하는 기본 패딩(px). 후단 ROI 추출/시각화에서 여백을 확장하므로 0 유지
    constexpr int kRoiPadding = 0;
    // 미세 잔점 제거용 소형 Opening 커널 크기(px)
    constexpr int kSmallOpenKernelSize = 3;

    // 상/하/좌 외곽 마진과 우측 여백을 0으로 덮어 경계 노이즈가 후보로 잡히지 않게 무효화한다.
    void maskBorderMargins(cv::Mat& mask, int borderMargin, int rightIgnoreWidth)
    {
        if (mask.empty())
        {
            return;
        }

        const int rows = mask.rows;
        const int cols = mask.cols;
        if (rows <= 0 || cols <= 0)
        {
            return;
        }

        const int safeMargin = std::clamp(borderMargin, 0, std::min(rows, cols) / 2);
        const int safeRightIgnore = std::clamp(rightIgnoreWidth, 0, cols);

        if (safeMargin > 0)
        {
            mask.rowRange(0, safeMargin).setTo(0);
            mask.rowRange(rows - safeMargin, rows).setTo(0);
            mask.colRange(0, safeMargin).setTo(0);
        }

        if (safeRightIgnore > 0)
        {
            mask.colRange(cols - safeRightIgnore, cols).setTo(0);
        }
    }

    // 사각 영역에 패딩을 적용한 뒤 영상 경계(0 ~ width/height) 안쪽으로 클리핑한다.
    cv::Rect padAndClipRect(const cv::Rect& rect, int pad, const cv::Size& imageSize)
    {
        if (imageSize.width <= 0 || imageSize.height <= 0 || rect.empty())
        {
            return cv::Rect();
        }

        const int safePad = std::max(0, pad);
        const cv::Rect expanded(
            rect.x - safePad,
            rect.y - safePad,
            rect.width + safePad * 2,
            rect.height + safePad * 2);

        const cv::Rect imageBounds(0, 0, imageSize.width, imageSize.height);
        return expanded & imageBounds;
    }

    // 너무 넓은 사선/병합 박스를 중심 기준으로 최대 허용 크기 이내로 축소해 과대 ROI를 방지한다.
    cv::Rect clampOversizedRect(
        const cv::Rect& rect,
        const cv::Size& imageSize,
        double maxSizeRatio)
    {
        if (rect.empty() || imageSize.width <= 0 || imageSize.height <= 0)
        {
            return cv::Rect();
        }

        if (maxSizeRatio <= 0.0)
        {
            return rect;
        }

        const int maxW = std::max(1, static_cast<int>(std::lround(imageSize.width * maxSizeRatio)));
        const int maxH = std::max(1, static_cast<int>(std::lround(imageSize.height * maxSizeRatio)));

        if (rect.width <= maxW && rect.height <= maxH)
        {
            return rect;
        }

        const int clampedW = std::min(rect.width, maxW);
        const int clampedH = std::min(rect.height, maxH);
        const int centerX = rect.x + rect.width / 2;
        const int centerY = rect.y + rect.height / 2;

        const cv::Rect clamped(
            centerX - clampedW / 2,
            centerY - clampedH / 2,
            clampedW,
            clampedH);

        const cv::Rect imageBounds(0, 0, imageSize.width, imageSize.height);
        return clamped & imageBounds;
    }

    // 좌/우/상/하 외곽 경계에 붙으면서 두께가 지나치게 얇은 라인 노이즈인지 판별한다.
    bool isThinBorderLineNoise(
        const cv::Rect& rect,
        const cv::Size& imageSize,
        int margin,
        int maxLineThickness)
    {
        if (rect.empty() || imageSize.width <= 0 || imageSize.height <= 0)
        {
            return false;
        }

        const bool touchesLeftOrRight =
            (rect.x <= margin) || ((rect.x + rect.width) >= (imageSize.width - margin));
        const bool touchesTopOrBottom =
            (rect.y <= margin) || ((rect.y + rect.height) >= (imageSize.height - margin));

        const bool thinVerticalLine =
            touchesLeftOrRight && (rect.width <= maxLineThickness);
        const bool thinHorizontalLine =
            touchesTopOrBottom && (rect.height <= maxLineThickness);

        return thinVerticalLine || thinHorizontalLine;
    }

    // 두 사각 영역이 겹치거나 지정한 간격(gap) 이내에 있는지 확인한다.
    bool isNearOrOverlapping(const cv::Rect& a, const cv::Rect& b, int gap)
    {
        const int safeGap = std::max(0, gap);
        const int aRight = a.x + a.width;
        const int aBottom = a.y + a.height;
        const int bRight = b.x + b.width;
        const int bBottom = b.y + b.height;

        const bool xOverlap = (a.x <= bRight + safeGap) && (b.x <= aRight + safeGap);
        const bool yOverlap = (a.y <= bBottom + safeGap) && (b.y <= aBottom + safeGap);
        return xOverlap && yOverlap;
    }

    // 인접/중첩된 후보 박스들을 병합하되, 합집합이 허용 상한을 넘으면 연쇄 팽창을 제한한다.
    std::vector<cv::Rect> mergeNearbyRects(
        const std::vector<cv::Rect>& rects,
        int gap,
        const cv::Size& imageSize,
        double maxSizeRatio)
    {
        std::vector<cv::Rect> merged;
        merged.reserve(rects.size());

        const bool hasLimit = (maxSizeRatio > 0.0) && (imageSize.width > 0) && (imageSize.height > 0);
        const int maxMergedW = hasLimit
            ? std::max(1, static_cast<int>(std::lround(imageSize.width * maxSizeRatio)))
            : 0;
        const int maxMergedH = hasLimit
            ? std::max(1, static_cast<int>(std::lround(imageSize.height * maxSizeRatio)))
            : 0;

        for (const auto& rect : rects)
        {
            if (rect.empty())
            {
                continue;
            }

            cv::Rect current = rect;
            bool didMerge = true;

            while (didMerge)
            {
                didMerge = false;
                for (auto it = merged.begin(); it != merged.end(); )
                {
                    if (isNearOrOverlapping(*it, current, gap))
                    {
                        const cv::Rect unionRect = current | *it;
                        if (hasLimit && (unionRect.width > maxMergedW || unionRect.height > maxMergedH))
                        {
                            ++it;
                            continue;
                        }

                        current = unionRect;
                        it = merged.erase(it);
                        didMerge = true;
                    }
                    else
                    {
                        ++it;
                    }
                }
            }

            merged.push_back(current);
        }

        return merged;
    }

    // 두 박스 간 교집합 면적을 작은 박스 면적으로 나눈 겹침 비율을 계산한다.
    double calcOverlapRatio(const cv::Rect& a, const cv::Rect& b)
    {
        const cv::Rect inter = a & b;
        if (inter.empty())
        {
            return 0.0;
        }

        const double interArea = static_cast<double>(inter.area());
        const double minArea = static_cast<double>(std::min(a.area(), b.area()));
        if (minArea <= 0.0)
        {
            return 0.0;
        }

        return interArea / minArea;
    }

    // 지정된 길이와 각도(degree)의 1px 선형 구조 요소(커널)를 생성한다.
    cv::Mat createLineKernel(int length, double angleDeg)
    {
        const int kSize = std::max(3, (length % 2 == 0) ? (length + 1) : length);
        cv::Mat lineBase = cv::Mat::zeros(kSize, kSize, CV_8U);
        const int center = kSize / 2;

        const double rad = angleDeg * CV_PI / 180.0;
        const double halfLen = static_cast<double>(kSize - 1) * 0.5;
        const int dx = static_cast<int>(std::lround(std::cos(rad) * halfLen));
        const int dy = static_cast<int>(std::lround(std::sin(rad) * halfLen));

        cv::line(
            lineBase,
            cv::Point(center - dx, center - dy),
            cv::Point(center + dx, center + dy),
            cv::Scalar(255),
            1);

        return lineBase;
    }

    // 전처리된 마스크에서 면적/크기/외곽 라인 노이즈 기준을 통과한 일반 결함 후보를 추출한다.
    std::vector<cv::Rect> extractContourCandidates(
        const cv::Mat& preprocessed,
        double minArea,
        const InspectionConfig& config)
    {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(preprocessed, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        std::vector<cv::Rect> candidates;
        candidates.reserve(contours.size());

        const cv::Size imageSize = preprocessed.size();

        for (const auto& contour : contours)
        {
            if (cv::contourArea(contour) < minArea)
            {
                continue;
            }

            const cv::Rect region = cv::boundingRect(contour);
            if (region.width < config.minDefectSideLength ||
                region.height < config.minDefectSideLength)
            {
                continue;
            }

            if (isThinBorderLineNoise(
                region,
                imageSize,
                config.borderMargin,
                config.maxBorderLineThickness))
            {
                continue;
            }

            candidates.push_back(clampOversizedRect(region, imageSize, config.MaxRoiSizeRatio));
        }

        return candidates;
    }

    // 다방향 선형 MORPH_CLOSE 응답을 합친 뒤 면적/길이/종횡비 기준으로 스크래치 후보를 추출한다.
    std::vector<cv::Rect> extractScratchCandidates(
        const cv::Mat& binaryImage,
        const InspectionConfig& config)
    {
        std::vector<cv::Rect> scratchCandidates;
        if (binaryImage.empty())
        {
            return scratchCandidates;
        }

        const double angles[] = { 0.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0, 150.0 };
        cv::Mat combinedResponse = cv::Mat::zeros(binaryImage.size(), CV_8U);

        for (double angle : angles)
        {
            const cv::Mat kernel = createLineKernel(config.scratchLineKernelLength, angle);
            cv::Mat closed;
            cv::morphologyEx(binaryImage, closed, cv::MORPH_CLOSE, kernel);
            cv::bitwise_or(combinedResponse, closed, combinedResponse);
        }

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(combinedResponse, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        const cv::Size imageSize = binaryImage.size();
        scratchCandidates.reserve(contours.size());

        for (const auto& contour : contours)
        {
            const double area = cv::contourArea(contour);
            if (area < config.scratchMinArea)
            {
                continue;
            }

            const cv::RotatedRect rotBox = cv::minAreaRect(contour);
            const double major = static_cast<double>(std::max(rotBox.size.width, rotBox.size.height));
            const double minor = static_cast<double>(
                std::max(std::min(rotBox.size.width, rotBox.size.height), 1.0f));

            if (major < static_cast<double>(config.scratchMinLength))
            {
                continue;
            }

            if (config.scratchMinAspectRatio > 0.0 &&
                (major / minor) < config.scratchMinAspectRatio)
            {
                continue;
            }

            const cv::Rect region = cv::boundingRect(contour);
            if (region.empty() || isThinBorderLineNoise(
                region,
                imageSize,
                config.borderMargin,
                config.maxBorderLineThickness))
            {
                continue;
            }

            scratchCandidates.push_back(clampOversizedRect(region, imageSize, config.MaxRoiSizeRatio));
        }

        return scratchCandidates;
    }
} // namespace

// 미세 점 노이즈 제거(MORPH_OPEN) 후 내부 구멍 메움(MORPH_CLOSE)을 순차 수행한다.
cv::Mat DefectDetector::preprocess(const cv::Mat& binaryImage, int morphologyKernelSize) const
{
    if (binaryImage.empty())
    {
        return cv::Mat();
    }

    cv::Mat cleaned = binaryImage.clone();

    if (kSmallOpenKernelSize > 1)
    {
        const cv::Mat openKernel = cv::getStructuringElement(
            cv::MORPH_ELLIPSE,
            cv::Size(kSmallOpenKernelSize, kSmallOpenKernelSize));
        cv::morphologyEx(cleaned, cleaned, cv::MORPH_OPEN, openKernel);
    }

    if (morphologyKernelSize > 1)
    {
        const cv::Mat closeKernel = cv::getStructuringElement(
            cv::MORPH_ELLIPSE,
            cv::Size(morphologyKernelSize, morphologyKernelSize));
        cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, closeKernel);
    }

    return cleaned;
}

// 전처리 기반 컨투어 후보와 원본/마스킹 기반 스크래치 후보를 하나로 합쳐 반환한다.
std::vector<cv::Rect> DefectDetector::extractCandidates(
    const cv::Mat& preprocessed,
    const cv::Mat& scratchSource,
    double minArea,
    const InspectionConfig& config) const
{
    std::vector<cv::Rect> candidates = extractContourCandidates(preprocessed, minArea, config);

    const std::vector<cv::Rect> scratchCandidates = extractScratchCandidates(scratchSource, config);
    candidates.insert(candidates.end(), scratchCandidates.begin(), scratchCandidates.end());

    return candidates;
}

// 후보 박스를 병합·클리핑·크기제한·정렬한 뒤 겹침 비율 기준으로 중복 영역을 제거해 최종 ROI를 만든다.
std::vector<cv::Rect> DefectDetector::finalizeRegions(
    const std::vector<cv::Rect>& candidates,
    const cv::Size& imageSize,
    const InspectionConfig& config) const
{
    const std::vector<cv::Rect> merged =
        mergeNearbyRects(candidates, config.mergeGapPixels, imageSize, config.MaxRoiSizeRatio);

    const int minSide = std::max(1, config.minDefectSideLength);
    std::vector<cv::Rect> padded;
    padded.reserve(merged.size());

    for (const auto& rect : merged)
    {
        const cv::Rect clipped = padAndClipRect(rect, kRoiPadding, imageSize);
        const cv::Rect bounded = clampOversizedRect(clipped, imageSize, config.MaxRoiSizeRatio);
        if (bounded.width >= minSide && bounded.height >= minSide)
        {
            padded.push_back(bounded);
        }
    }

    std::sort(padded.begin(), padded.end(), [](const cv::Rect& lhs, const cv::Rect& rhs) {
        return lhs.area() > rhs.area();
        });

    std::vector<cv::Rect> finalized;
    finalized.reserve(padded.size());

    for (const auto& rect : padded)
    {
        bool isDuplicate = false;
        for (const auto& kept : finalized)
        {
            if (calcOverlapRatio(kept, rect) >= config.overlapRatioThreshold)
            {
                isDuplicate = true;
                break;
            }
        }

        if (!isDuplicate)
        {
            finalized.push_back(rect);
        }
    }

    return finalized;
}

// 최소 면적 인자만 받는 기존 호출부 호환용 오버로드
InspectionResult DefectDetector::defect(const cv::Mat& binaryImage, double minArea) const
{
    InspectionConfig config;
    if (minArea > 0.0)
    {
        config.MinDefectArea = minArea;
    }
    return defect(binaryImage, config);
}

// 설정(InspectionConfig)을 적용해 외곽 마스킹, 전처리, 후보 추출, ROI 확정을 수행한다.
InspectionResult DefectDetector::defect(
    const cv::Mat& binaryImage,
    const InspectionConfig& config) const
{
    InspectionResult result;

    if (binaryImage.empty())
    {
        result.message = "검사할 이미지가 비어 있습니다.";
        return result;
    }

    cv::Mat workingBinary = binaryImage.clone();
    maskBorderMargins(workingBinary, config.borderMargin, config.rightIgnoreWidth);

    const cv::Mat preprocessed = preprocess(workingBinary, config.morphologyKernelSize);
    const std::vector<cv::Rect> candidates =
        extractCandidates(preprocessed, workingBinary, config.MinDefectArea, config);
    result.defectRegions = finalizeRegions(candidates, workingBinary.size(), config);

    result.success = true;
    result.defectCount = static_cast<int>(result.defectRegions.size());
    result.passed = (result.defectCount == 0);
    result.message = result.passed
        ? "결함이 검출되지 않았습니다."
        : "결함 후보가 검출되었습니다.";

    return result;
}
