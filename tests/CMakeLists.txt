# Unit tests build a tiny random model and need no downloads.
foreach(name kernels model sampler session thread_pool tokenizer)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE tinyinfer::tinyinfer tinyinfer_flags)
  target_include_directories(test_${name} PRIVATE ${PROJECT_SOURCE_DIR}/src)
  add_test(NAME ${name} COMMAND test_${name})
endforeach()

# Compares with values recorded from llama2.c. Needs scripts/download_model.sh;
# reported as skipped when the model is missing.
add_executable(test_reference test_reference.cpp)
target_link_libraries(test_reference PRIVATE tinyinfer::tinyinfer tinyinfer_flags)
add_test(NAME reference
  COMMAND test_reference ${PROJECT_SOURCE_DIR}/models ${CMAKE_CURRENT_SOURCE_DIR}/data)
set_tests_properties(reference PROPERTIES SKIP_RETURN_CODE 77)
