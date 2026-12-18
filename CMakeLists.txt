cmake_minimum_required(VERSION 3.16)
project(king CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(king_core
  src/image.cpp
  src/bpe.cpp
  src/lm.cpp
  src/vq.cpp
)
target_include_directories(king_core PUBLIC include)
target_compile_options(king_core PRIVATE -O3 -ffast-math)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(king_core PRIVATE -march=native)
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(king_core PUBLIC OpenMP::OpenMP_CXX)
  message(STATUS "OpenMP enabled")
endif()

function(king_app name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} king_core)
  target_compile_options(${name} PRIVATE -O3 -ffast-math)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(${name} PRIVATE -march=native)
  endif()
endfunction()

king_app(king_preview apps/preview.cpp)
king_app(king_gradcheck apps/gradcheck.cpp)
king_app(king_train_vq apps/train_vq.cpp)
king_app(king_train_bpe apps/train_bpe.cpp)
king_app(king_dump_codes apps/dump_codes.cpp)
king_app(king_train_lm apps/train_lm.cpp)
king_app(king_generate apps/generate.cpp)
king_app(king_ckpt_info apps/ckpt_info.cpp)
king_app(king_bench_vq apps/bench_vq.cpp)
king_app(king_bench_lm apps/bench_lm.cpp)
king_app(king_bench_gemm apps/bench_gemm.cpp)
king_app(king_bench_block apps/bench_block.cpp)
king_app(vq_roundtrip apps/vq_roundtrip.cpp)
