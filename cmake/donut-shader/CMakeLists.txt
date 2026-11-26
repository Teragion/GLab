# Donut compiles the upstream shaders. This target builds GLab's replacements
# and assembles the framework shader directory used by the application.
set(patched_dir "${CMAKE_CURRENT_BINARY_DIR}/patched")
set(patch_targets)
set(patched_binaries)

if(DONUT_WITH_VULKAN)
    include(patch-vulkan-shaders.cmake)
    donut_patch_vulkan_shaders(ssao-rgba16f passes/ssao_compute_cs passes/ssao_blur_cs)
endif()

if(DONUT_WITH_STATIC_SHADERS)
    add_custom_target(donut-shader)
else()
    set(platforms)
    if(DONUT_WITH_DX12)
        list(APPEND platforms dxil)
    endif()
    if(DONUT_WITH_VULKAN)
        list(APPEND platforms spirv)
    endif()
    add_custom_target(donut-shader
        COMMAND "${CMAKE_COMMAND}"
            "-Dupstream=${DONUT_SHADERS_OUTPUT_DIR}" "-Dpatched=${patched_dir}"
            "-Ddestination=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/framework"
            "-Dplatforms=${platforms}" "-Doverrides=${patched_binaries}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/deploy.cmake"
        VERBATIM)
endif()

add_dependencies(donut-shader donut_shaders ${patch_targets})
add_dependencies(donut_render donut-shader)
set_target_properties(donut-shader PROPERTIES FOLDER "AO Lab")
