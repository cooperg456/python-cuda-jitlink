cmake_minimum_required(VERSION 3.27 FATAL_ERROR)
project(numba-device-callbacks LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

nanobind_add_module(_elementwise STABLE_ABI src/elementwise.cpp)
target_link_libraries(_elementwise PRIVATE CUDA::cudart CUDA::nvJitLink)

add_library(elementwise_kernel OBJECT src/elementwise.cu)
set_target_properties(elementwise_kernel PROPERTIES
    CUDA_FATBIN_COMPILATION ON
    CUDA_ARCHITECTURES OFF
)
target_compile_options(elementwise_kernel PRIVATE -arch=lto_75 -rdc=true)

install(TARGETS _elementwise LIBRARY DESTINATION elementwise)
install(FILES $<TARGET_OBJECTS:elementwise_kernel>
        DESTINATION elementwise RENAME elementwise.fatbin)
