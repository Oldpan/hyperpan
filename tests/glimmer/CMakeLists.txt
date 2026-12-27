add_executable(glimmer_verify verify.cpp)
target_link_libraries(glimmer_verify PRIVATE glimmer_engine)

add_executable(glimmer_cpu cpu.cpp)
target_link_libraries(glimmer_cpu PRIVATE glimmer_text)

get_directory_property(glimmer_options COMPILE_OPTIONS)
list(REMOVE_ITEM glimmer_options "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
set_property(DIRECTORY PROPERTY COMPILE_OPTIONS ${glimmer_options})
add_executable(glimmer_kernels kernels.cu)
target_include_directories(glimmer_kernels PRIVATE ../../src/glimmer/kern/tensorfold)
target_link_libraries(glimmer_kernels PRIVATE CUDA::cudart_static CUDA::cuda_driver)

add_executable(glimmer_model model.cpp)
target_link_libraries(glimmer_model PRIVATE glimmer_engine glimmer_text CUDA::cupti)

add_executable(glimmer_http_fixture http.cpp ../../src/glimmer/server/output.cpp ../../src/glimmer/server/sample.cpp)
target_link_libraries(glimmer_http_fixture PRIVATE glimmer_text glimmer_engine glimmer_copy fp4_server)

add_executable(glimmer_spec spec.cpp)
target_link_libraries(glimmer_spec PRIVATE glimmer_engine glimmer_text CUDA::cupti)
