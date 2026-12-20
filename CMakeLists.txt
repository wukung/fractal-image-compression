cmake_minimum_required(VERSION 3.21)
project(FractalImageCompression VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

find_package(Threads REQUIRED)
find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets)

# Core codec library (no Qt dependency so it can be reused by CLI/GPU backends)
add_library(fic_core STATIC
    src/core/Codec.cpp
    src/core/Codec.h
    src/core/Types.h
)

target_include_directories(fic_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(fic_core
    PUBLIC
        Threads::Threads
)

if(MSVC)
    set(FIC_WARN_FLAGS /W4)
else()
    set(FIC_WARN_FLAGS -Wall -Wextra -Wpedantic)
endif()

if(MSVC)
    target_compile_options(fic_core PRIVATE ${FIC_WARN_FLAGS} /O2)
else()
    target_compile_options(fic_core PRIVATE ${FIC_WARN_FLAGS})
endif()

# Qt6 desktop GUI application
add_executable(fic_gui
    src/app/main.cpp
    src/app/MainWindow.cpp
    src/app/MainWindow.h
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
add_executable(fic_tests
    tests/test_codec.cpp
)

target_compile_options(fic_tests PRIVATE ${FIC_WARN_FLAGS})

target_link_libraries(fic_tests
    PRIVATE
        fic_core
        Qt6::Gui
)

add_test(NAME fic_tests COMMAND fic_tests)
