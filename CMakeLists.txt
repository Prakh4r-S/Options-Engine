cmake_minimum_required(VERSION 3.14)
project(OptionsEngine LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(options_engine main.cpp)

enable_testing()
add_executable(options_engine_tests tests/test_options_engine.cpp)
target_include_directories(options_engine_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME options_engine_tests COMMAND options_engine_tests)
