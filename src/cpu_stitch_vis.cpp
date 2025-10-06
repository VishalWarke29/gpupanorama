#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>

static void blendSimple(const cv::Mat& base,const cv::Mat& overlay,cv::Mat& out){
  out = base.clone();
  cv::Rect roi(0,0, std::min(overlay.cols,out.cols), std::min(overlay.rows,out.rows));
  if(roi.width<=0 || roi.height<=0) return;
  cv::Mat o = overlay(roi), d = out(roi);
  cv::max(d, o, d);
}

int main(int argc,char** argv){
  if(argc<3){
    std::cout<<"Usage: cpu_vis left.png right.png [--out_prefix name]\n";
    return 0;
  }
  std::string leftPath = argv[1], rightPath = argv[2], outPrefix = "pano_cpu";
  for(int i=3;i<argc;i++){
    if(std::string(argv[i])=="--out_prefix" && i+1<argc) outPrefix = argv[++i];
  }

  cv::Mat L = cv::imread(leftPath, cv::IMREAD_GRAYSCALE);
  cv::Mat R = cv::imread(rightPath, cv::IMREAD_GRAYSCALE);
  if(L.empty()||R.empty()){ std::cerr<<"Failed to read images\n"; return 1; }

  auto orb = cv::ORB::create(2000);
  std::vector<cv::KeyPoint> kL,kR; cv::Mat dL,dR;
  orb->detectAndCompute(L, cv::noArray(), kL, dL);
  orb->detectAndCompute(R, cv::noArray(), kR, dR);
  if(dL.empty()||dR.empty()){ std::cerr<<"No features\n"; return 1; }

  cv::BFMatcher bf(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> knn; bf.knnMatch(dL, dR, knn, 2);
  std::vector<cv::DMatch> good;
  std::vector<cv::Point2f> pL,pR;
  for(const auto& v: knn){
    if(v.size()<2) continue;
    if(v[0].distance < 0.75f*v[1].distance){
      good.push_back(v[0]);
      pL.push_back(kL[v[0].queryIdx].pt);
      pR.push_back(kR[v[0].trainIdx].pt);
    }
  }
  if(pL.size()<8){ std::cerr<<"Too few good matches: "<<pL.size()<<"\n"; return 1; }

  cv::Mat inlierMask;
  cv::Mat H = cv::findHomography(pL, pR, cv::RANSAC, 3.0, inlierMask);
  if(H.empty()){ std::cerr<<"Homography failed\n"; return 1; }

  // draw inlier matches
  std::vector<char> maskVec(inlierMask.begin<uchar>(), inlierMask.end<uchar>());
  cv::Mat vis;
  cv::drawMatches(L, kL, R, kR, good, vis, cv::Scalar(0,255,0), cv::Scalar(0,0,255), maskVec, cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
  cv::imwrite("matches.jpg", vis);

  // warp + blend
  cv::Mat Lw; cv::warpPerspective(L, Lw, H, R.size());
  cv::Mat pano; blendSimple(Lw, R, pano);
  cv::imwrite((outPrefix + ".jpg").c_str(), pano);
  std::cout<<"Saved "<<outPrefix<<".jpg and matches.jpg\n";
  return 0;
}
