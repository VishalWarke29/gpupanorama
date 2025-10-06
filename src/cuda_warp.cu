#include <opencv2/opencv.hpp>
#include "cuda_warp.hpp"
// For reliability in Colab, use CPU warp; you can swap in a CUDA warp later.
void warp_and_blend_cuda(const cv::Mat& Lf,const cv::Mat& Rf,const cv::Mat& H,cv::Mat& pano){
  cv::Mat Lw; cv::warpPerspective(Lf, Lw, H, Rf.size());
  cv::max(Lw, Rf, pano);
}
