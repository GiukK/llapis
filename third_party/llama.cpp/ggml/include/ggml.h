// Not llama.cpp's file: the one macro that its JSON file asks of it.
#pragma once

#include <cstdio>
#include <cstdlib>

#define GGML_ASSERT(x) ((x) ? (void) 0 : (std::fprintf(stderr, "JSON, line %d: %s is not so\n", __LINE__, #x), std::abort()))
