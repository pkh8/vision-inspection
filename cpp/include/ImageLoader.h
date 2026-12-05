#pragma once

#include <opencv2/core/mat.hpp>
#include <string>


class ImageLoader
{
public:
    cv::Mat load(const std::string& imagePath) const;
};
