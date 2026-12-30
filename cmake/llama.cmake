# The parts of llama.cpp that the chat uses: the engine for chat templates, JSON, the Unicode tables
# and the HTTP library.
set(LLAMA third_party/llama.cpp)
file(GLOB LLAMA_SOURCES CONFIGURE_DEPENDS
  ${LLAMA}/common/*.cpp ${LLAMA}/common/jinja/*.cpp ${LLAMA}/src/*.cpp)
add_library(llama_parts STATIC ${LLAMA_SOURCES} ${LLAMA}/vendor/cpp-httplib/httplib.cpp)
target_include_directories(llama_parts SYSTEM PUBLIC
  ${LLAMA} ${LLAMA}/common ${LLAMA}/ggml/include ${LLAMA}/vendor)
target_compile_definitions(llama_parts PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_compile_options(llama_parts PRIVATE /utf-8 /bigobj /w)
target_link_libraries(llama_parts PUBLIC ws2_32 shell32)
