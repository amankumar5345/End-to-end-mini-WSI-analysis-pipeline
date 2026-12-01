cmake_minimum_required(VERSION 3.20)
project(wsipipe_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "Optional ONNX Runtime install prefix")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}/include"
  PATH_SUFFIXES onnxruntime)
if(NOT ONNXRUNTIME_INCLUDE_DIR)
  message(FATAL_ERROR "onnxruntime_cxx_api.h not found (set ONNXRUNTIME_ROOT or install libonnxruntime-dev)")
endif()

find_library(ONNXRUNTIME_LIBRARY
  NAMES onnxruntime
  HINTS "${ONNXRUNTIME_ROOT}/lib")
if(NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR "onnxruntime library not found (set ONNXRUNTIME_ROOT or install libonnxruntime-dev)")
endif()

add_executable(wsipipe_infer src/main.cpp)
target_include_directories(wsipipe_infer PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(wsipipe_infer PRIVATE
  ${OpenCV_LIBS}
  ${ONNXRUNTIME_LIBRARY})
set_target_properties(wsipipe_infer PROPERTIES
  BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
  INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib")
