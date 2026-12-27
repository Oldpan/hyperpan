# Match the GB10 reference's fused arithmetic. Other directories retain Hyperpan's --fmad=false.
get_directory_property(glimmer_options COMPILE_OPTIONS)
list(REMOVE_ITEM glimmer_options "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "${glimmer_options}")
add_library(glimmer_engine STATIC kern/kernels.cu load/weights.cpp engine/engine.cpp)
target_include_directories(glimmer_engine PRIVATE kern/tensorfold)
target_compile_options(glimmer_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
target_link_libraries(glimmer_engine PUBLIC fp4_json fp4_gpu CUDA::cuda_driver)
