cmake_minimum_required(VERSION 3.16)
project(king CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(king_core
  src/image.cpp
)
target_include_directories(king_core PUBLIC include)
target_compile_options(king_core PRIVATE -O3 -ffast-math)

function(king_app name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} king_core)
  target_compile_options(${name} PRIVATE -O3 -ffast-math)
endfunction()

king_app(king_preview apps/preview.cpp)
king_app(king_gradcheck apps/gradcheck.cpp)
