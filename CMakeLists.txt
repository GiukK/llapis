cmake_minimum_required(VERSION 3.24)
if(NOT CMAKE_BUILD_TYPE)   # before project(), which would choose Debug on Windows
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Release, RelWithDebInfo or Debug")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING
      "native: this PC's card. For RTX 20 to 50: 75-real;86-real;89-real;120-real")
endif()
project(llapis VERSION 0.1.0 LANGUAGES CXX)
if(NOT MSVC)
  message(FATAL_ERROR "CMake has found ${CMAKE_CXX_COMPILER}, but this project needs Visual Studio's compiler. "
                      "Delete this build folder and start again in an \"x64 Native Tools\" prompt.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)

include(cmake/llama.cmake)

option(LLAPIS_ENGINE "OFF: build the tests instead of the engine, without the CUDA Toolkit" ON)
if(NOT LLAPIS_ENGINE)
  enable_testing()
  add_subdirectory(tests)
  return()
endif()

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
include(cmake/strata.cmake)
file(GLOB_RECURSE ENGINE_SOURCES CONFIGURE_DEPENDS src/*.cpp src/*.cu)
add_executable(llapis ${ENGINE_SOURCES} ${STRATA_SOURCES} cmake/utf8.manifest)
target_include_directories(llapis PRIVATE src)
# SYSTEM here, and /W4 below: warnings only for our own code
target_include_directories(llapis SYSTEM PRIVATE
  third_party/strata/include third_party/strata/third_party/ggml)
target_compile_definitions(llapis PRIVATE
  ${STRATA_DEFINES} STRATA_VERSION="0.1.75.2" LLAPIS_VERSION="${PROJECT_VERSION}"
  _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(llapis PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
# 4211 is in the code that nvcc generates
set_property(SOURCE ${ENGINE_SOURCES} APPEND PROPERTY COMPILE_OPTIONS
  $<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/wd4211>)
set_property(SOURCE ${STRATA_SOURCES} APPEND PROPERTY COMPILE_OPTIONS
  $<$<COMPILE_LANGUAGE:CXX>:/w> "$<$<COMPILE_LANGUAGE:CUDA>:-w;-Xcompiler=/w>")
target_link_libraries(llapis PRIVATE
  llama_parts CUDA::cublas CUDA::cublasLt CUDA::cudart CUDA::cuda_driver delayimp)

# cuBLAS is loaded when needed, so that without it the program can say what is missing
string(REGEX REPLACE "^([0-9]+).*" "\\1" CUDA_MAJOR "${CMAKE_CUDA_COMPILER_VERSION}")
target_compile_definitions(llapis PRIVATE LLAPIS_DELAYED_BLAS="cublas64_${CUDA_MAJOR}.dll")
target_link_options(llapis PRIVATE LINKER:/STACK:8388608
  LINKER:/DELAYLOAD:cublas64_${CUDA_MAJOR}.dll LINKER:/DELAYLOAD:cublasLt64_${CUDA_MAJOR}.dll)

# At every build, because these change without the program. The page is replaced whole: the names of
# its files change too.
add_custom_target(files ALL
  COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different
          ${CMAKE_SOURCE_DIR}/data ${CMAKE_BINARY_DIR}/data
  COMMAND ${CMAKE_COMMAND} -E rm -rf ${CMAKE_BINARY_DIR}/page
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/page ${CMAKE_BINARY_DIR}/page)

# The package for a release: cpack --config build/CPackConfig.cmake -B build
# It includes the NVIDIA libraries that their licence allows a program to distribute.
cmake_path(GET CMAKE_CUDA_COMPILER PARENT_PATH CUDA_BIN)
foreach(name cublas64 cublasLt64)
  set(dll "${CUDA_BIN}/x64/${name}_${CUDA_MAJOR}.dll")
  if(NOT EXISTS "${dll}")   # CUDA was installed from its separate parts
    set(dll "${CUDA_BIN}/${name}_${CUDA_MAJOR}.dll")
  endif()
  install(FILES "${dll}" DESTINATION .)
endforeach()
install(TARGETS llapis RUNTIME DESTINATION .)
install(DIRECTORY page data docs DESTINATION .)
install(FILES models/README.md DESTINATION models)   # not the folder, which may contain a model
install(FILES README.md CONTRIBUTING.md LICENSE THIRD_PARTY_LICENSES.txt DESTINATION .)
install(DIRECTORY third_party ui DESTINATION licences
        FILES_MATCHING PATTERN "LICENSE*" PATTERN "NOTICE*" PATTERN "PROVENANCE.md")
find_file(CUDA_EULA NAMES EULA.txt LICENSE PATHS "${CUDA_BIN}/.." NO_DEFAULT_PATH)
install(FILES "${CUDA_EULA}" DESTINATION licences RENAME NVIDIA-CUDA-EULA.txt)
set(CPACK_GENERATOR ZIP)
set(CPACK_PACKAGE_NAME llapis)
set(CPACK_PACKAGE_FILE_NAME "llapis-${PROJECT_VERSION}-windows-x64")
include(CPack)
