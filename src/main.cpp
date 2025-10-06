#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include "cuda_match.hpp"
#include "cuda_warp.hpp"

static void toFloat01(const cv::Mat& u8, cv::Mat& f32){ u8.convertTo(f32, CV_32F, 1.0/255.0); }

int main(int argc,char** argv){
  if(argc<3){ std::cout<<"Usage: gpupanorama left.png right.png\n"; return 0; }
  cv::Mat L = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
  cv::Mat R = cv::imread(argv[2], cv::IMREAD_GRAYSCALE);
  if(L.empty()||R.empty()){ std::cerr<<"Failed to read images\n"; return 1; }

  auto orb = cv::ORB::create(2000);
  std::vector<cv::KeyPoint> kL,kR; cv::Mat dL,dR;
  orb->detectAndCompute(L, cv::noArray(), kL, dL);
  orb->detectAndCompute(R, cv::noArray(), kR, dR);
  if(dL.empty()||dR.empty()){ std::cerr<<"No features\n"; return 1; }

  std::vector<int> bestIdx; std::vector<uint8_t> bestDist;
  bf_match_host(std::vector<uint8_t>(dL.datastart,dL.dataend),
                std::vector<uint8_t>(dR.datastart,dR.dataend),
                dL.rows, dR.rows, bestIdx, bestDist);

  std::vector<cv::Point2f> pL,pR;
  for(int i=0;i<dL.rows;i++){
    int j=bestIdx[i]; if(j<0) continue;
    if(bestDist[i] < 50){
      pL.push_back(kL[i].pt);
      pR.push_back(kR[j].pt);
    }
  }
  if(pL.size()<8){ std::cerr<<"Too few matches: "<<pL.size()<<"\n"; return 1; }

  cv::Mat H = cv::findHomography(pL, pR, cv::RANSAC, 3.0);
  if(H.empty()){ std::cerr<<"Homography failed\n"; return 1; }

  cv::Mat Lf,Rf,pano;
  toFloat01(L,Lf); toFloat01(R,Rf);
  warp_and_blend_cuda(Lf,Rf,H,pano);
  if(pano.empty()){ std::cerr<<"Pano empty\n"; return 1; }

  cv::Mat u8; pano.convertTo(u8, CV_8U, 255.0);
  cv::imwrite("pano.jpg", u8);
  std::cout<<"Saved pano.jpg\n";
  return 0;
}
