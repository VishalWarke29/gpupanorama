#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <vector>
#include <cstdint>

__global__ void bfKernel(const uint8_t* descL, const uint8_t* descR,
                         int nL, int nR, int dim,
                         int* bestIdx, uint8_t* bestDist){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i>=nL) return;
  const uint8_t* L = descL + i*dim;
  int bestJ=-1, bestD=1e9;
  for(int j=0;j<nR;j++){
    const uint8_t* R = descR + j*dim;
    int d=0;
    for(int k=0;k<dim;k++) d += __popc(L[k]^R[k]);
    if(d<bestD){ bestD=d; bestJ=j; }
  }
  bestIdx[i]=bestJ; bestDist[i]=bestD>255?255:bestD;
}

void bf_match_host(const std::vector<uint8_t>& descL,
                   const std::vector<uint8_t>& descR,
                   int nL, int nR,
                   std::vector<int>& bestIdx,
                   std::vector<uint8_t>& bestDist){
  const int dim=32;
  uint8_t *dL=nullptr,*dR=nullptr; int *dIdx=nullptr; uint8_t *dDist=nullptr;
  cudaMalloc(&dL, (size_t)nL*dim); cudaMalloc(&dR, (size_t)nR*dim);
  cudaMemcpy(dL, descL.data(), (size_t)nL*dim, cudaMemcpyHostToDevice);
  cudaMemcpy(dR, descR.data(), (size_t)nR*dim, cudaMemcpyHostToDevice);
  cudaMalloc(&dIdx, nL*sizeof(int)); cudaMalloc(&dDist, nL*sizeof(uint8_t));

  int threads=256, blocks=(nL+threads-1)/threads;
  bfKernel<<<blocks,threads>>>(dL,dR,nL,nR,dim,dIdx,dDist);

  bestIdx.resize(nL); bestDist.resize(nL);
  cudaMemcpy(bestIdx.data(), dIdx, nL*sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(bestDist.data(), dDist, nL*sizeof(uint8_t), cudaMemcpyDeviceToHost);

  cudaFree(dL); cudaFree(dR); cudaFree(dIdx); cudaFree(dDist);
}
