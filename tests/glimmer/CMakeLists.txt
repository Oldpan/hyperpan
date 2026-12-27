add_executable(glimmer_verify verify.cpp)
target_link_libraries(glimmer_verify PRIVATE glimmer_engine)

add_executable(glimmer_cpu cpu.cpp)
target_link_libraries(glimmer_cpu PRIVATE glimmer_text)
