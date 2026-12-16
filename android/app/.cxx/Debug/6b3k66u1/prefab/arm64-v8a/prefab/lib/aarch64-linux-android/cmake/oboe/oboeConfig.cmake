if(NOT TARGET oboe::oboe)
add_library(oboe::oboe SHARED IMPORTED)
set_target_properties(oboe::oboe PROPERTIES
    IMPORTED_LOCATION "C:/Users/Adity/.gradle/caches/9.7.1/transforms/5c0c6e47cd00f3a4fd632ce8f88614cb/transformed/oboe-1.9.3/prefab/modules/oboe/libs/android.arm64-v8a/liboboe.so"
    INTERFACE_INCLUDE_DIRECTORIES "C:/Users/Adity/.gradle/caches/9.7.1/transforms/5c0c6e47cd00f3a4fd632ce8f88614cb/transformed/oboe-1.9.3/prefab/modules/oboe/include"
    INTERFACE_LINK_LIBRARIES ""
)
endif()

