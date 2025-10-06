cmake_minimum_required(VERSION 3.18)
project(gpupanorama LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED core imgproc highgui features2d calib3d imgcodecs)

# ---------- CPU baseline (stable) ----------
add_executable(cpu_stitch
  src/cpu_stitch.cpp
)
target_link_libraries(cpu_stitch PRIVATE ${OpenCV_LIBS})

# ---------- CPU stitch with visualization (saves matches.jpg) ----------
add_executable(cpu_vis
  src/cpu_stitch_vis.cpp
)
target_link_libraries(cpu_vis PRIVATE ${OpenCV_LIBS})

# ---------- (optional) GPU matcher demo ----------
find_package(CUDAToolkit)
if (CUDAToolkit_FOUND)
  add_executable(gpupanorama
    src/main.cpp
    src/cuda_match.cu
    src/cuda_warp.cu
  )
  target_include_directories(gpupanorama PRIVATE include)
  target_link_libraries(gpupanorama PRIVATE ${OpenCV_LIBS} CUDA::cudart)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")
  set_property(TARGET gpupanorama PROPERTY CUDA_ARCHITECTURES 75;80;86;89;90)
endif()
