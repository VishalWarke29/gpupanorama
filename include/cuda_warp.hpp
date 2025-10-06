#pragma once
#include <opencv2/core.hpp>
void warp_and_blend_cuda(const cv::Mat& Lf,const cv::Mat& Rf,const cv::Mat& H,cv::Mat& pano);
