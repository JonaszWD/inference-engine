# Stand-alone project that uses an installed copy of the library.
cmake_minimum_required(VERSION 3.21)
project(tinyinfer_consumer CXX)
find_package(tinyinfer 0.1 REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE tinyinfer::tinyinfer)
