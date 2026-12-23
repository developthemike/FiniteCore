cmake_minimum_required(VERSION 3.20)
project(FiniteCore VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Vulkan REQUIRED)
find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)
find_package(glfw3 3.3 QUIET)
if(APPLE AND NOT DEFINED OpenMP_ROOT)
  # Apple's clang has no OpenMP runtime of its own; Homebrew's libomp is one, but it is
  # keg-only (not linked into the Homebrew prefix), so point FindOpenMP at it.
  foreach(dir /opt/homebrew/opt/libomp /usr/local/opt/libomp)
    if(EXISTS ${dir}/include/omp.h)
      set(OpenMP_ROOT ${dir})
      break()
    endif()
  endforeach()
endif()
find_package(OpenMP QUIET COMPONENTS CXX)

if(Vulkan_GLSLANG_VALIDATOR_EXECUTABLE)
  set(GLSLANG_VALIDATOR ${Vulkan_GLSLANG_VALIDATOR_EXECUTABLE})
else()
  find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)
endif()

# ---- shaders: GLSL -> SPIR-V embedded as C arrays ---------------------------------
set(SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(SHADER_OUT ${CMAKE_CURRENT_BINARY_DIR}/generated/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})
set(SHADERS
  explicit_step.comp cg_init.comp cg_init_check.comp cg_spmv.comp cg_update.comp
  cg_direction.comp apply_delta.comp
  field.vert field.frag line.vert line.frag text.vert text.frag
  surface.vert slice.vert scene.frag line3d.vert line3d.frag)
set(SHADER_HEADERS)
foreach(SH ${SHADERS})
  string(REPLACE "." "_" VAR ${SH})
  set(OUT ${SHADER_OUT}/${VAR}.h)
  add_custom_command(
    OUTPUT ${OUT}
    COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.3 --vn spv_${VAR} -o ${OUT} ${SHADER_DIR}/${SH}
    DEPENDS ${SHADER_DIR}/${SH} ${SHADER_DIR}/common.glsl ${SHADER_DIR}/colormaps.glsl ${SHADER_DIR}/scene.glsl
    COMMENT "Compiling shader ${SH}"
    VERBATIM)
  list(APPEND SHADER_HEADERS ${OUT})
endforeach()

# ---- executable ----------------------------------------------------------------------
add_executable(finitecore
  src/main.cpp
  src/app.cpp
  src/config.cpp
  src/expr.cpp
  src/mesh.cpp
  src/problem.cpp
  src/fem.cpp
  src/cpu_solver.cpp
  src/gpu_solver.cpp
  src/renderer.cpp
  src/presenter.cpp
  src/image_io.cpp
  src/output.cpp
  src/simulation.cpp
  src/vk_context.cpp
  src/sparse.cpp
  src/amg.cpp
  src/elasticity.cpp
  src/elastic_output.cpp
  src/elastic_app.cpp
  src/antenna.cpp
  src/antenna_app.cpp
  src/antenna_view.cpp
  src/yagi.cpp
  src/yagi_app.cpp
  src/chart.cpp
  ${SHADER_HEADERS})
target_include_directories(finitecore PRIVATE src ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(finitecore PRIVATE Vulkan::Vulkan ZLIB::ZLIB Threads::Threads)
if(WIN32)
  # UTF-8 as the process code page: argv, fopen and ifstream take UTF-8 paths.
  target_sources(finitecore PRIVATE src/finitecore.manifest)
  target_compile_definitions(finitecore PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
  # /utf-8: sources and string literals are UTF-8; /Zc:__cplusplus: report the real
  # language version; /Zc:preprocessor: the standard preprocessor (for _Pragma).
  target_compile_options(finitecore PRIVATE /W4 /utf-8 /permissive- /Zc:__cplusplus /Zc:preprocessor)
  # Visual Studio solution: F5 runs the simple plate from the repository folder.
  set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT finitecore)
  set_target_properties(finitecore PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    VS_DEBUGGER_COMMAND_ARGUMENTS "configs/simple_plate.ini")
else()
  target_compile_options(finitecore PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
endif()
if(CMAKE_GENERATOR STREQUAL "Xcode")
  # Xcode project: Run (Cmd-R) runs the simple plate from the repository folder.
  set_target_properties(finitecore PROPERTIES
    XCODE_GENERATE_SCHEME ON
    XCODE_SCHEME_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    XCODE_SCHEME_ARGUMENTS "configs/simple_plate.ini")
endif()

if(OpenMP_CXX_FOUND)
  target_link_libraries(finitecore PRIVATE OpenMP::OpenMP_CXX)
  message(STATUS "FiniteCore: OpenMP found - multithreaded elasticity solver")
else()
  message(STATUS "FiniteCore: OpenMP not found - the elasticity solver runs on one thread")
endif()

if(glfw3_FOUND)
  target_link_libraries(finitecore PRIVATE glfw)
  target_compile_definitions(finitecore PRIVATE FC_HAVE_GLFW=1)
  message(STATUS "FiniteCore: GLFW found - live window enabled")
else()
  message(STATUS "FiniteCore: GLFW not found - building headless only")
endif()
