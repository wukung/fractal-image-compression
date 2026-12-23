cmake_minimum_required(VERSION 3.21)
project(FractalImageCompression VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

find_package(Threads REQUIRED)
find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets Test)

option(FIC_ENABLE_METAL "Enable Apple Metal fused compute shader backend on macOS" ON)
option(FIC_ENABLE_ACCELERATE "Enable Apple Accelerate BLAS backend on macOS" ON)
option(FIC_ENABLE_CUDA "Enable NVIDIA CUDA/cuBLAS backend if available" ON)
option(FIC_ENABLE_MKL "Enable Intel oneMKL backend if available" ON)

# Core codec library (no Qt dependency so it can be reused by CLI/GPU backends)
add_library(fic_core STATIC
    src/core/BlockOps.h
    src/core/Codec.h
    src/core/ColorConvert.cpp
    src/core/ColorConvert.h
    src/core/ComputeBackend.cpp
    src/core/ComputeBackend.h
    src/core/Deblock.cpp
    src/core/Deblock.h
    src/core/Decoder.cpp
    src/core/DomainPool.cpp
    src/core/DomainPool.h
    src/core/DomainSearch.cpp
    src/core/DomainSearch.h
    src/core/Encoder.cpp
    src/core/FicFormat.cpp
    src/core/KdTreeSearcher.cpp
    src/core/KdTreeSearcher.h
    src/core/CpuDomainSearch.cpp
    src/core/CpuDomainSearch.h
    src/core/Parallel.h
    src/core/Quadtree.cpp
    src/core/Quadtree.h
    src/core/Quantizer.h
    src/core/Types.h
    src/core/backends/BlasBackend.cpp
    src/core/backends/BlasBackend.h
    src/core/backends/CpuBackend.cpp
    src/core/backends/CpuBackend.h
    src/core/backends/NativeBlasBackends.h
)

target_include_directories(fic_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(fic_core
    PUBLIC
        Threads::Threads
)

# Platform parallel matrix-acceleration backends (optional, auto-detected)
set(FIC_METAL_ENABLED OFF)
if(APPLE AND FIC_ENABLE_METAL)
    find_library(METAL_FRAMEWORK Metal)
    find_library(FOUNDATION_FRAMEWORK Foundation)
    if(METAL_FRAMEWORK AND FOUNDATION_FRAMEWORK)
        message(STATUS "FIC backend enabled: Apple Metal (${METAL_FRAMEWORK})")
        set(FIC_METAL_ENABLED ON)
        target_sources(fic_core PRIVATE src/core/backends/MetalBackend.mm)
        set_source_files_properties(src/core/backends/MetalBackend.mm PROPERTIES
            COMPILE_OPTIONS "-fobjc-arc"
        )
        target_compile_definitions(fic_core PRIVATE FIC_HAVE_METAL=1)
        target_link_libraries(fic_core PRIVATE ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    endif()
endif()

set(FIC_ACCELERATE_ENABLED OFF)
if(APPLE AND FIC_ENABLE_ACCELERATE)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
    if(ACCELERATE_FRAMEWORK)
        message(STATUS "FIC backend enabled: Apple Accelerate (${ACCELERATE_FRAMEWORK})")
        set(FIC_ACCELERATE_ENABLED ON)
        target_sources(fic_core PRIVATE src/core/backends/AccelerateBackend.cpp)
        target_compile_definitions(fic_core PRIVATE FIC_HAVE_ACCELERATE=1)
        target_link_libraries(fic_core PRIVATE ${ACCELERATE_FRAMEWORK})
    endif()
endif()

if(FIC_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            enable_language(CUDA)
            message(STATUS "FIC backend enabled: NVIDIA CUDA/cuBLAS (${CUDAToolkit_VERSION})")
            set_target_properties(fic_core PROPERTIES
                CUDA_STANDARD 17
                CUDA_STANDARD_REQUIRED ON
            )
            target_sources(fic_core PRIVATE src/core/backends/CudaBackend.cu)
            target_compile_definitions(fic_core PRIVATE FIC_HAVE_CUDA=1)
            target_link_libraries(fic_core PRIVATE CUDA::cudart CUDA::cublas)
        endif()
    endif()
endif()

# Each BLAS backend lives in its own translation unit, so Accelerate and oneMKL
# no longer have header conflicts. Skip MKL on Apple only when Accelerate is
# already enabled to avoid ambiguous CBLAS link order.
if(FIC_ENABLE_MKL AND NOT FIC_ACCELERATE_ENABLED)
    find_package(MKL CONFIG QUIET)
    if(MKL_FOUND)
        message(STATUS "FIC backend enabled: Intel oneMKL")
        target_sources(fic_core PRIVATE src/core/backends/OneMklBackend.cpp)
        target_compile_definitions(fic_core PRIVATE FIC_HAVE_MKL=1)
        target_link_libraries(fic_core PRIVATE MKL::MKL)
    endif()
elseif(FIC_ENABLE_MKL AND FIC_ACCELERATE_ENABLED)
    message(STATUS "FIC backend skipped: Intel oneMKL (Apple Accelerate already enabled)")
endif()

if(MSVC)
    set(FIC_WARN_FLAGS /W4)
else()
    set(FIC_WARN_FLAGS -Wall -Wextra -Wpedantic)
endif()

if(MSVC)
    target_compile_options(fic_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${FIC_WARN_FLAGS}> $<$<COMPILE_LANGUAGE:CXX>:/O2>)
else()
    target_compile_options(fic_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${FIC_WARN_FLAGS}>)
endif()

# Qt6 desktop GUI application
add_executable(fic_gui
    src/app/main.cpp
    src/app/MainWindow.cpp
    src/app/MainWindow.h
)

set_target_properties(fic_gui PROPERTIES
    MACOSX_BUNDLE TRUE
    MACOSX_BUNDLE_BUNDLE_NAME "Fractal Image Compression"
    MACOSX_BUNDLE_GUI_IDENTIFIER "com.wukung.fractal-image-compression"
    MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
    MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
    WIN32_EXECUTABLE TRUE
)

target_compile_options(fic_gui PRIVATE ${FIC_WARN_FLAGS})

target_link_libraries(fic_gui
    PRIVATE
        fic_core
        Qt6::Core
        Qt6::Gui
        Qt6::Widgets
)

# Command-line tool for quick testing and benchmarking
add_executable(fic_cli
    src/cli/main.cpp
)

target_compile_options(fic_cli PRIVATE ${FIC_WARN_FLAGS})

target_link_libraries(fic_cli
    PRIVATE
        fic_core
        Qt6::Gui
)

# Unit tests
enable_testing()

# Pure C++20 core tests (no Qt dependency)
add_executable(fic_core_tests
    tests/test_codec.cpp
)

target_compile_options(fic_core_tests PRIVATE ${FIC_WARN_FLAGS})
if(FIC_ACCELERATE_ENABLED)
    target_compile_definitions(fic_core_tests PRIVATE FIC_HAVE_ACCELERATE=1)
endif()
if(FIC_METAL_ENABLED)
    target_compile_definitions(fic_core_tests PRIVATE FIC_HAVE_METAL=1)
endif()

target_link_libraries(fic_core_tests
    PRIVATE
        fic_core
)

add_test(NAME fic_core_tests COMMAND fic_core_tests)

# Qt6::Test suite for ImageConv and ImageIO
add_executable(fic_qt_tests
    tests/test_qt_io.cpp
)

target_compile_options(fic_qt_tests PRIVATE ${FIC_WARN_FLAGS})

target_link_libraries(fic_qt_tests
    PRIVATE
        fic_core
        Qt6::Gui
        Qt6::Test
)

add_test(NAME fic_qt_tests COMMAND fic_qt_tests)
