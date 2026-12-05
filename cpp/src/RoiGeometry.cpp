#include "RoiGeometry.h"

#include <algorithm>
#include <cmath>

cv::Rect computeExpandedSquareRoi(
    const cv::Rect& box,
    int imageWidth,
    int imageHeight,
    double paddingRatio,
    int minSide
)
{
    if (box.empty() || imageWidth <= 0 || imageHeight <= 0)
    {
        return {};
    }

    const double clampedPadding = std::max(0.0, paddingRatio);
    const double expandedW = static_cast<double>(box.width) * (1.0 + clampedPadding);
    const double expandedH = static_cast<double>(box.height) * (1.0 + clampedPadding);

    int side = static_cast<int>(std::ceil(std::max(expandedW, expandedH)));
    side = std::max(side, std::max(1, minSide));
    side = std::min(side, std::min(imageWidth, imageHeight));

    const double centerX = static_cast<double>(box.x) + static_cast<double>(box.width) * 0.5;
    const double centerY = static_cast<double>(box.y) + static_cast<double>(box.height) * 0.5;

    int x = static_cast<int>(std::round(centerX - static_cast<double>(side) * 0.5));
    int y = static_cast<int>(std::round(centerY - static_cast<double>(side) * 0.5));

    x = std::clamp(x, 0, std::max(0, imageWidth - side));
    y = std::clamp(y, 0, std::max(0, imageHeight - side));

    return cv::Rect(x, y, side, side);
}
