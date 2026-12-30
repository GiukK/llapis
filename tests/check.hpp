// Used by every test: must() reports what is wrong and goes on, done() returns the exit code.
#pragma once

#include <cstdio>
#include <string>

inline int failed = 0;

inline void must(bool good, const std::string& what) {
    if (!good) {
        std::printf("FAILED %s\n", what.c_str());
        ++failed;
    }
}

inline void same(const std::string& got, const std::string& want, const std::string& what) {
    if (got != want) {
        std::printf("FAILED %s\n  got  %s\n  want %s\n", what.c_str(), got.c_str(), want.c_str());
        ++failed;
    }
}

inline int done() {
    std::printf(failed ? "%d failed\n" : "all good\n", failed);
    return failed != 0;
}
