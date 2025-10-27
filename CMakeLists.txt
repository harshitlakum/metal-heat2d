cmake_minimum_required(VERSION 3.20)
project(metal-heat2d LANGUAGES CXX OBJCXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD 17)

set(METAL_SRC ${CMAKE_SOURCE_DIR}/src/heat2d.metal)
set(METALLIB ${CMAKE_BINARY_DIR}/heat2d.metallib)
add_custom_command(
  OUTPUT ${METALLIB}
  COMMAND xcrun -sdk macosx metal -c ${METAL_SRC} -o ${CMAKE_BINARY_DIR}/heat2d.air
  COMMAND xcrun -sdk macosx metallib ${CMAKE_BINARY_DIR}/heat2d.air -o ${METALLIB}
  DEPENDS ${METAL_SRC}
  COMMENT "Building Metal library"
)

add_executable(metal-heat2d src/main.mm ${METALLIB})
target_link_libraries(metal-heat2d "-framework Metal" "-framework Foundation")
add_custom_command(TARGET metal-heat2d POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${METALLIB} $<TARGET_FILE_DIR:metal-heat2d>/heat2d.metallib)
