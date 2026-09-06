cmake_minimum_required(VERSION 3.16)

project(E8Q LANGUAGES CXX)

option(E8Q_BUILD_EXAMPLE "Build the minimal E8Q usage example" ON)

add_library(e8q src/ivf_index.cpp)
add_library(e8q::e8q ALIAS e8q)

target_compile_features(e8q PUBLIC cxx_std_17)
target_include_directories(e8q PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_options(e8q PRIVATE -Wall -Wextra -Wpedantic)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(e8q PUBLIC OpenMP::OpenMP_CXX)
endif()

if(E8Q_BUILD_EXAMPLE)
    add_executable(e8q_basic_search examples/basic_search.cpp)
    target_link_libraries(e8q_basic_search PRIVATE e8q::e8q)
endif()
