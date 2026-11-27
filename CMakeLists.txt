cmake_minimum_required(VERSION 3.12)
project(slap LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# linalg.h includes <omp.h>, so OpenMP is mandatory
find_package(OpenMP REQUIRED)

# header-only library: just an include path + OpenMP
add_library(slap INTERFACE)
target_include_directories(slap INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(slap INTERFACE OpenMP::OpenMP_CXX)

# every .cpp in example/ becomes its own executable and its own ctest test
enable_testing()
file(GLOB EXAMPLE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cpp)

foreach(src ${EXAMPLE_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE slap)
  target_compile_options(${name} PRIVATE -Wall)
  add_test(NAME ${name} COMMAND ${name})
endforeach()
