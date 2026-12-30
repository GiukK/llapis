# The tests that need no card, no model and no CUDA Toolkit. docs/BUILDING.md says how to run them.
function(llapis_test name)
  add_executable(${name}_test ${name}_test.cpp)
  foreach(f ${ARGN})
    target_sources(${name}_test PRIVATE ${CMAKE_SOURCE_DIR}/src/${f})
  endforeach()
  target_include_directories(${name}_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_include_directories(${name}_test SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/third_party/strata/include)
  target_compile_definitions(${name}_test PRIVATE
    _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN NOMINMAX LLAPIS_VERSION="test"
    LLAPIS_DATA="${CMAKE_SOURCE_DIR}/data")
  target_compile_options(${name}_test PRIVATE /utf-8 /W4)
  target_link_libraries(${name}_test PRIVATE llama_parts)
  add_test(NAME ${name} COMMAND ${name}_test)
  set_tests_properties(${name} PROPERTIES TIMEOUT 120)
endfunction()

llapis_test(system system.cpp)
llapis_test(settings settings.cpp process.cpp)
llapis_test(text text.cpp models/qwen4/answer.cpp)
llapis_test(evict evict.cpp forecast.cpp system.cpp)
llapis_test(server text.cpp models/qwen4/answer.cpp process.cpp chat.cpp server.cpp settings.cpp)

# This one needs the real model, and is run by hand
add_executable(model_test model_test.cpp)
target_compile_definitions(model_test PRIVATE
  _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(model_test PRIVATE /utf-8 /W4)
target_link_libraries(model_test PRIVATE llama_parts)
