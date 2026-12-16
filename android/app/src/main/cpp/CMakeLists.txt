cmake_minimum_required(VERSION 3.22.1)
project("muteirl_native" LANGUAGES CXX)

find_package(oboe REQUIRED CONFIG)

add_library(muteirl_native SHARED
    muteirl_native.cpp
)

target_compile_options(muteirl_native PRIVATE
    -O3
    -ffast-math
    -Wall
    -Wextra
)

target_link_libraries(muteirl_native
    oboe::oboe
    log
    android
)
