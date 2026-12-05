#pragma once

#include <opencv2/core/types.hpp>

cv::Rect computeExpandedSquareRoi(
    const cv::Rect& box,
    int imageWidth,
    int imageHeight,
    double paddingRatio,
    int minSide
);
