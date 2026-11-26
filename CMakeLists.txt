# AO Lab — real-time AO test bed built on NVIDIA Donut.
# Root layout follows Donut-Samples/CMakeLists.txt; the app target follows examples/rt_shadows.

cmake_minimum_required(VERSION 3.18)

project(ao_lab)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

if (MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
set(DONUT_SHADERS_OUTPUT_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/framework")

# Donut's directional SSAO UAVs contain signed world-space directions on both backends.
find_package(Git REQUIRED)
set(ssao_patch "${CMAKE_CURRENT_SOURCE_DIR}/cmake/donut-ssao-rgba16f.patch")
set(donut_dir "${CMAKE_CURRENT_SOURCE_DIR}/external/donut")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ssao_patch}"
    "${donut_dir}/shaders/passes/ssao_compute_cs.hlsl" "${donut_dir}/shaders/passes/ssao_blur_cs.hlsl")
execute_process(COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${ssao_patch}"
    WORKING_DIRECTORY "${donut_dir}" RESULT_VARIABLE ssao_already_patched ERROR_QUIET)
if (NOT ssao_already_patched EQUAL 0)
    execute_process(COMMAND "${GIT_EXECUTABLE}" apply "${ssao_patch}"
        WORKING_DIRECTORY "${donut_dir}" RESULT_VARIABLE ssao_patch_result ERROR_VARIABLE ssao_patch_error)
    if (NOT ssao_patch_result EQUAL 0)
        message(FATAL_ERROR "Cannot apply the Donut SSAO format patch: ${ssao_patch_error}")
    endif()
endif()

add_subdirectory(external/donut)

# Optional: build the unmodified Donut-Samples Feature Demo against the same Donut,
# for side-by-side parity checks (stage 0). Needs reference/Donut-Samples to be cloned.
option(AO_LAB_BUILD_FEATURE_DEMO "Also build Donut-Samples feature_demo for parity checks" OFF)
if (AO_LAB_BUILD_FEATURE_DEMO AND EXISTS "${CMAKE_SOURCE_DIR}/reference/Donut-Samples/feature_demo/FeatureDemo.cpp")
    add_executable(feature_demo WIN32 "${CMAKE_SOURCE_DIR}/reference/Donut-Samples/feature_demo/FeatureDemo.cpp")
    target_link_libraries(feature_demo donut_render donut_app donut_engine)
    set_target_properties(feature_demo PROPERTIES FOLDER "Reference")
endif()

# ---------------------------------------------------------------------------
# AO Lab application
# ---------------------------------------------------------------------------

include(cmake/compileshaders.cmake)  # copy of Donut's, also exports ShaderMake args for hot reload

set(project ao_lab)
set(folder "AO Lab")

file(GLOB_RECURSE ao_lab_shaders CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/shaders/*.hlsl"
    "${CMAKE_SOURCE_DIR}/shaders/*.hlsli"
    "${CMAKE_SOURCE_DIR}/shaders/*.h")
file(GLOB_RECURSE ao_lab_sources CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_SOURCE_DIR}/src/*.h")

ao_lab_compile_shaders(
    TARGET ${project}_shaders
    PROJECT_NAME "AO Lab"
    CONFIG ${CMAKE_SOURCE_DIR}/shaders/shaders.cfg
    SOURCES ${ao_lab_shaders}
    FOLDER ${folder}
    INCLUDES ${CMAKE_SOURCE_DIR}/shaders
    IGNORE_INCLUDES cmath vaShared.hlsl   # #ifdef-guarded includes in shaders/xegtao/XeGTAO.h/.hlsli; ShaderMake's dependency scan ignores #ifdef
    DXIL ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/${project}/dxil
    SPIRV_DXC ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/${project}/spirv
)

add_executable(${project} WIN32 ${ao_lab_sources})
target_include_directories(${project} PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/shaders")
target_link_libraries(${project} donut_render donut_app donut_engine)
# Lets the shader hot reload pick bin/shaders/ao_lab_shaders_<platform>_<CONFIG>.args
target_compile_definitions(${project} PRIVATE AO_LAB_CONFIG="$<CONFIG>" AO_LAB_SHADER_TARGET="${project}_shaders")
add_dependencies(${project} ${project}_shaders)
set_target_properties(${project} PROPERTIES FOLDER ${folder})
source_group(TREE "${CMAKE_SOURCE_DIR}/src" PREFIX "src" FILES ${ao_lab_sources})

if (MSVC)
    target_compile_options(${project} PRIVATE /W3 /MP)
    set_property(DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT ${project})
endif()
