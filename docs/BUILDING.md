# Building

You need Windows 10 or 11, Visual Studio 2022 with C++, the CUDA Toolkit 13, CMake 3.24 or later, and
Ninja. In an "x64 Native Tools" prompt:

```
cmake -G Ninja -B build
cmake --build build
```

This builds `build\llapis.exe` for the card in this PC. To build for every card from RTX 20 to RTX 50,
which takes four times as long, add this to the first command:

```
-DCMAKE_CUDA_ARCHITECTURES="75-real;86-real;89-real;120-real"
```

`cpack --config build/CPackConfig.cmake -B build` makes the package for a release.

## Tests

The tests take a minute, and need neither a card, nor the model, nor the CUDA Toolkit:

```
cmake -G Ninja -B build-tests -DLLAPIS_ENGINE=OFF
cmake --build build-tests
ctest --test-dir build-tests
```

They cover the settings, the search for the model's files, text and function calls, the choice of
the expert that leaves the RAM, and the whole chat with a simulated engine.

To test the engine itself you need the model. This runs the real program for about a minute and
checks its answers:

```
build-tests\tests\model_test.exe build\llapis.exe %LOCALAPPDATA%\llapis\settings.json
```

## Tested hardware

| Processor | Card | |
|---|---|---|
| Ryzen 9 7845HX | RTX 4070 Laptop, 8 GB | developed and measured here |
| Ryzen 7 5800X, no AVX-512 | RTX 3090 | works |

The RTX 20 code has only run on the RTX 4070, and the RTX 50 code has never run. No Intel processor
has been tried. If you have any of these, please [tell us how it goes](../CONTRIBUTING.md).
