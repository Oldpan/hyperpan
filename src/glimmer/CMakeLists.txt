# Match the GB10 reference's fused arithmetic. Other directories retain Hyperpan's --fmad=false.
get_directory_property(glimmer_options COMPILE_OPTIONS)
list(REMOVE_ITEM glimmer_options "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
option(HYPERPAN_GLIMMER_LINEINFO "Keep CUDA line information for Glimmer profiling" OFF)
if(NOT HYPERPAN_GLIMMER_LINEINFO)
    list(REMOVE_ITEM glimmer_options "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>")
endif()
set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "${glimmer_options}")
add_library(glimmer_engine STATIC
    kern/kernels.cu kern/vision.cu load/weights.cpp
    engine/engine.cpp engine/round.cpp engine/vision.cpp
    vision/config.cpp vision/weights.cpp vision/media.cpp)
target_include_directories(glimmer_engine PRIVATE kern/tensorfold)
target_compile_options(glimmer_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
target_link_libraries(glimmer_engine PUBLIC fp4_json fp4_gpu fp4_media fp4_engine_sha256 CUDA::cuda_driver)

find_path(GLIMMER_PCRE_INCLUDE pcre2.h HINTS "$ENV{CONDA_PREFIX}/include" "$ENV{HOME}/miniconda3/include")
find_library(GLIMMER_PCRE NAMES pcre2-8 libpcre2-8.so.0)
add_library(glimmer_text STATIC text/tokenizer.cpp chat/chat.cpp chat/reply.cpp)
if(GLIMMER_PCRE_INCLUDE AND GLIMMER_PCRE)
    target_include_directories(glimmer_text SYSTEM PRIVATE "${GLIMMER_PCRE_INCLUDE}")
    target_link_libraries(glimmer_text PRIVATE "${GLIMMER_PCRE}")
else()
    target_link_libraries(glimmer_text PRIVATE pcre2-8)
endif()
target_link_libraries(glimmer_text PUBLIC fp4_json fp4_text)

# Lookup, edit tracking and the opt-in corpus have no Qwen model state.
add_library(glimmer_copy STATIC ../engine/lookup.cpp ../engine/edit_copy.cpp ../engine/corpus.cpp ../engine/policy.cpp)
target_link_libraries(glimmer_copy PRIVATE CUDA::cudart_static)
add_executable(hyperpan-glimmer server/main.cpp server/output.cpp server/sample.cpp)
target_link_libraries(hyperpan-glimmer PRIVATE glimmer_text glimmer_engine glimmer_copy fp4_server)

add_executable(glimmer_vision_cpu EXCLUDE_FROM_ALL vision/tests/cpu.cpp)
target_link_libraries(glimmer_vision_cpu PRIVATE glimmer_engine)
add_executable(glimmer_vision_kernels EXCLUDE_FROM_ALL vision/tests/kernels.cu)
target_include_directories(glimmer_vision_kernels PRIVATE kern/tensorfold)
target_compile_options(glimmer_vision_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
target_link_libraries(glimmer_vision_kernels PRIVATE CUDA::cudart_static)
add_executable(glimmer_vision_probe EXCLUDE_FROM_ALL vision/tests/probe.cpp)
target_link_libraries(glimmer_vision_probe PRIVATE glimmer_engine glimmer_text)

add_executable(glimmer_server_cpu EXCLUDE_FROM_ALL vision/tests/server.cpp)
target_link_libraries(glimmer_server_cpu PRIVATE glimmer_text glimmer_engine glimmer_copy fp4_server)
