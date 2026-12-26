# Stand-in for LM's xmake build (xmake unavailable on aarch64 without GitHub).
# Replicates xmake.lua targets exactly, driven by the same env vars:
#   INFINI_ROOT, HPCC_PATH, PYBIND11_INCLUDE, PYTHON_INCLUDE_DIR, INFINILM_CXX11_ABI
cmake_minimum_required(VERSION 3.20)
project(infinilm LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

set(LM_SRC "$ENV{LM_SRC}")
set(INFINI_ROOT "$ENV{INFINI_ROOT}")
set(HPCC_ROOT "$ENV{HPCC_PATH}")
set(PYBIND11_INCLUDE "$ENV{PYBIND11_INCLUDE}")
set(PYTHON_INCLUDE_DIR "$ENV{PYTHON_INCLUDE_DIR}")

add_compile_definitions(
  INFINILM_MARS
  INFINI_OPS_USE_OPERATOR_CALL_INSTANTIATIONS=1
  _GLIBCXX_USE_CXX11_ABI=$ENV{INFINILM_CXX11_ABI}
  USE_INFINIRT_GRAPH
)
include_directories(
  ${LM_SRC}/csrc
  ${LM_SRC}/third_party/spdlog/include
  ${LM_SRC}/third_party/json/single_include/
  ${HPCC_ROOT}/include
  ${INFINI_ROOT}/include
  ${INFINI_ROOT}/include/infiniccl
  ${PYBIND11_INCLUDE}
  ${PYTHON_INCLUDE_DIR}
)
link_directories(${INFINI_ROOT}/lib ${INFINI_ROOT}/lib64)

file(GLOB_RECURSE RUNTIME_SRC
  ${LM_SRC}/csrc/runtime/*.cc
  ${LM_SRC}/csrc/execution/trace/op_trace.cc
  ${LM_SRC}/csrc/execution/graph/graph.cc
)
add_library(infinilm_runtime SHARED ${RUNTIME_SRC})
target_link_libraries(infinilm_runtime PRIVATE infiniops infiniccl infinirt)
set_target_properties(infinilm_runtime PROPERTIES
  BUILD_RPATH "\$ORIGIN" LINK_FLAGS "-Wl,--no-undefined")

file(GLOB_RECURSE ENGINE_SRC
  ${LM_SRC}/csrc/*.cpp
  ${LM_SRC}/csrc/*.cc
)
list(FILTER ENGINE_SRC EXCLUDE REGEX ".*/csrc/runtime/.*")
add_library(_infinilm SHARED ${ENGINE_SRC})
set_target_properties(_infinilm PROPERTIES
  OUTPUT_NAME "_infinilm"
  PREFIX ""
  SUFFIX ".so"
  BUILD_RPATH "\$ORIGIN/infinilm/_lib")
target_link_libraries(_infinilm PRIVATE infinilm_runtime infiniops infiniccl infinirt)

install(TARGETS infinilm_runtime DESTINATION ${CMAKE_BINARY_DIR}/out/infinilm/_lib)
install(TARGETS _infinilm DESTINATION ${CMAKE_BINARY_DIR}/out)
