cmake_minimum_required(VERSION 3.21)
project(tinyinfer VERSION 0.1.0 LANGUAGES CXX
        DESCRIPTION "A small transformer inference engine written from scratch")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(TINYINFER_NATIVE "Optimise for the build machine's CPU (enables AVX2 on x86)" ON)
option(TINYINFER_BUILD_APPS "Build the command-line program and the benchmark" ${PROJECT_IS_TOP_LEVEL})
option(TINYINFER_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(TINYINFER_WERROR "Treat warnings as errors" OFF)
set(TINYINFER_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. 'address,undefined' or 'thread'")

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)
if(APPLE)
  include(cmake/AppleStaleLibcxx.cmake)
endif()

# Flags for every target in this project. They are PRIVATE, so consumers of the
# library do not inherit them.
add_library(tinyinfer_flags INTERFACE)
if(MSVC)
  target_compile_options(tinyinfer_flags INTERFACE /W4 $<$<BOOL:${TINYINFER_WERROR}>:/WX>)
else()
  target_compile_options(tinyinfer_flags INTERFACE
    -Wall -Wextra -Wpedantic -Wshadow $<$<BOOL:${TINYINFER_WERROR}>:-Werror>)
endif()
if(TINYINFER_SANITIZE)
  target_compile_options(tinyinfer_flags INTERFACE
    -fsanitize=${TINYINFER_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_link_options(tinyinfer_flags INTERFACE -fsanitize=${TINYINFER_SANITIZE})
endif()

add_library(tinyinfer
  src/generate.cpp
  src/kernels.cpp
  src/model.cpp
  src/sampler.cpp
  src/session.cpp
  src/thread_pool.cpp
  src/tokenizer.cpp)
add_library(tinyinfer::tinyinfer ALIAS tinyinfer)

target_compile_features(tinyinfer PUBLIC cxx_std_20)
set_target_properties(tinyinfer PROPERTIES
  CXX_EXTENSIONS OFF
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR})
target_include_directories(tinyinfer
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(tinyinfer
  PUBLIC Threads::Threads
  PRIVATE $<BUILD_INTERFACE:tinyinfer_flags>)

if(TINYINFER_NATIVE AND NOT MSVC)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(tinyinfer PRIVATE -mcpu=native)
  else()
    target_compile_options(tinyinfer PRIVATE -march=native)
  endif()
endif()

if(TINYINFER_BUILD_APPS)
  add_executable(tinyinfer_cli apps/cli.cpp)
  set_target_properties(tinyinfer_cli PROPERTIES OUTPUT_NAME tinyinfer)
  add_executable(tinyinfer_bench apps/bench.cpp)
  foreach(app tinyinfer_cli tinyinfer_bench)
    target_link_libraries(${app} PRIVATE tinyinfer::tinyinfer tinyinfer_flags)
  endforeach()
  install(TARGETS tinyinfer_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(TINYINFER_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# Installation, so that other projects can use find_package(tinyinfer).
install(TARGETS tinyinfer EXPORT tinyinferTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/tinyinfer)
install(EXPORT tinyinferTargets NAMESPACE tinyinfer:: DESTINATION ${package_dir})
configure_package_config_file(cmake/tinyinferConfig.cmake.in tinyinferConfig.cmake
  INSTALL_DESTINATION ${package_dir})
write_basic_package_version_file(tinyinferConfigVersion.cmake COMPATIBILITY SameMinorVersion)
install(FILES ${PROJECT_BINARY_DIR}/tinyinferConfig.cmake
              ${PROJECT_BINARY_DIR}/tinyinferConfigVersion.cmake
  DESTINATION ${package_dir})
