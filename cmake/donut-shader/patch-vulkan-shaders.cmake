include("${donut_SOURCE_DIR}/compileshaders.cmake")
find_package(Git REQUIRED)

# Each shader name is relative to Donut's shaders/ and omits the .hlsl extension.
function(donut_patch_vulkan_shaders name)
    set(upstream "${donut_SOURCE_DIR}/shaders")
    set(config "${upstream}/DonutShaders.cfg")
    set(patch "${CMAKE_CURRENT_SOURCE_DIR}/patches/${name}.patch")
    set(scratch "${CMAKE_CURRENT_BINARY_DIR}/${name}/patch-input")
    set(staging "${CMAKE_CURRENT_BINARY_DIR}/${name}/shaders")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${config}" "${patch}")

    foreach(shader IN LISTS ARGN)
        configure_file("${upstream}/${shader}.hlsl" "${scratch}/shaders/${shader}.hlsl" COPYONLY)
        file(STRINGS "${config}" rules REGEX "^${shader}\\.hlsl[ \t]")
        if(NOT rules)
            message(FATAL_ERROR "Missing ${shader} permutations in ${config}")
        endif()
        list(APPEND shader_rules ${rules})
    endforeach()

    # Bound Git discovery so an in-tree build behaves like an out-of-tree build.
    set(apply "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}/${name}"
        "${GIT_EXECUTABLE}" apply)
    execute_process(COMMAND ${apply} --reverse --check "${patch}"
        WORKING_DIRECTORY "${scratch}" RESULT_VARIABLE already_patched ERROR_QUIET)
    if(NOT already_patched EQUAL 0)
        execute_process(COMMAND ${apply} "${patch}" WORKING_DIRECTORY "${scratch}"
            RESULT_VARIABLE result ERROR_VARIABLE error)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "Cannot apply Donut shader patch ${name}: ${error}")
        endif()
    endif()

    if(DONUT_WITH_STATIC_SHADERS)
        set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/${name}/compiled_shaders")
        set(output_format HEADER)
        set(extension spirv.h)
        target_include_directories(donut_render BEFORE PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/${name}")
    else()
        set(output_dir "${patched_dir}/spirv")
        set(output_format BINARY)
        set(extension bin)
    endif()
    foreach(shader IN LISTS ARGN)
        configure_file("${scratch}/shaders/${shader}.hlsl" "${staging}/${shader}.hlsl" COPYONLY)
        list(APPEND sources "${staging}/${shader}.hlsl")
        list(APPEND outputs "${shader}.${extension}")
        if(NOT DONUT_WITH_STATIC_SHADERS)
            list(APPEND patched_binaries "spirv/${shader}.bin")
        endif()
    endforeach()
    list(JOIN shader_rules "\n" config_text)
    file(CONFIGURE OUTPUT "${staging}/shaders.cfg" CONTENT "${config_text}\n" @ONLY)

    if(DONUT_WITH_AFTERMATH OR DONUT_EMBED_SHADER_PDBS)
        set(pdb_option --embedPDB)
    endif()
    set(target "donut-shader-${name}")
    donut_compile_shaders(TARGET ${target} CONFIG "${staging}/shaders.cfg"
        SOURCES ${sources} FOLDER "AO Lab" SPIRV_DXC "${output_dir}"
        OUTPUT_FORMAT ${output_format} BYPRODUCTS_SPIRV ${outputs}
        SHADERMAKE_OPTIONS_SPIRV "--hlsl2021 ${pdb_option}")
    set(patch_targets ${patch_targets} ${target} PARENT_SCOPE)
    set(patched_binaries ${patched_binaries} PARENT_SCOPE)
endfunction()
