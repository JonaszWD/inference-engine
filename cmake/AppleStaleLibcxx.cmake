# Some Macs have C++ library headers from an old Command Line Tools version in
# /Library/Developer/CommandLineTools/usr/include/c++. Clang prefers them over
# the current ones in the SDK, and C++20 code then fails to compile. If that is
# the case here, use the SDK's headers explicitly. Deleting the old directory
# fixes the machine for good.
include(CheckCXXSourceCompiles)

set(source "#include <atomic>\nint main() { std::atomic<int> a{0}; a.notify_all(); }")
set(CMAKE_REQUIRED_FLAGS "-std=c++20")
check_cxx_source_compiles("${source}" TINYINFER_LIBCXX_IS_CURRENT)
if(NOT TINYINFER_LIBCXX_IS_CURRENT)
  execute_process(COMMAND xcrun --show-sdk-path
    OUTPUT_VARIABLE sdk OUTPUT_STRIP_TRAILING_WHITESPACE)
  set(flags -nostdinc++ -isystem ${sdk}/usr/include/c++/v1)
  list(JOIN flags " " CMAKE_REQUIRED_FLAGS)
  string(APPEND CMAKE_REQUIRED_FLAGS " -std=c++20")
  check_cxx_source_compiles("${source}" TINYINFER_SDK_LIBCXX_WORKS)
  if(NOT TINYINFER_SDK_LIBCXX_WORKS)
    message(FATAL_ERROR "The C++ standard library is too old. Update Xcode or the Command Line Tools.")
  endif()
  message(STATUS "Outdated libc++ headers found; using those from ${sdk}")
  add_compile_options(${flags})
endif()
unset(CMAKE_REQUIRED_FLAGS)
