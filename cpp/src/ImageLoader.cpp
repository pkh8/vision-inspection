#include "ImageLoader.h"
#include <opencv2/imgcodecs.hpp>

cv::Mat ImageLoader::load(const std::string& imagePath) const
{
    return cv::imread(imagePath, cv::IMREAD_COLOR);
}
