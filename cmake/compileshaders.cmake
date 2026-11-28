#
# Copyright (c) 2014-2024, NVIDIA CORPORATION. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

# AO Lab: copied from external/donut/compileshaders.cmake (MIT, header above) so the Donut submodule stays untouched.
# Changes:
#   - function renamed to ao_lab_compile_shaders (donut_compile_shaders_all_platforms dropped)
#   - Debug builds compile DXIL with --embedPDB --optimization=0 and SPIR-V with --optimization=0
#   - the exact ShaderMake command of each platform (DXC paths only) is exported next to the executable as
#     bin/shaders/<TARGET>_<dxil|spirv>_<CONFIG>.args (one argument per line) for runtime hot reload

# Writes the ShaderMake command line (first line: ShaderMake executable) for the runtime shader hot reload.
function(_ao_lab_export_shadermake_args target platform command)
    list(POP_FRONT command)
    if (TARGET ShaderMake)
        set(shadermake_exe "$<TARGET_FILE:ShaderMake>")
    else()
        set(shadermake_exe "${SHADERMAKE_PATH}")
    endif()
    file(GENERATE
        OUTPUT "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/${target}_${platform}_$<CONFIG>.args"
        CONTENT "${shadermake_exe}
$<JOIN:${command},
>
")
endfunction()

set (NVRHI_DEFAULT_VK_REGISTER_OFFSETS
    --tRegShift 0
    --sRegShift 128
    --bRegShift 256
    --uRegShift 384)

function(_ao_lab_reject_dx11_shader_arguments)
    foreach(argument IN LISTS ARGN)
        if(argument STREQUAL "DXBC" OR argument STREQUAL "SHADERMAKE_OPTIONS_DXBC" OR
            argument STREQUAL "COMPILER_OPTIONS_DXBC" OR argument STREQUAL "BYPRODUCTS_DXBC")
            message(FATAL_ERROR "DX11 is not supported: the ${argument} shader argument has been removed. Use DXIL or SPIR-V.")
        endif()
    endforeach()
endfunction()

# Generates a build target that will compile shaders for a given config file
# Usage:
#
# donut_compile_shaders(TARGET <generated build target name>
#                       CONFIG <shader-config-file>
#                       SOURCES <list>
#                       [FOLDER <folder-in-visual-studio-solution>]
#                       [OUTPUT_FORMAT (HEADER|BINARY)]
#                       [DXIL <dxil-output-path>]
#                       [DXIL_SLANG <dxil-output-path>]
#                       [SPIRV_DXC <spirv-output-path>]
#                       [SPIRV_SLANG <spirv-output-path>]
#                       [SHADERMAKE_OPTIONS <string>]       -- arguments passed to ShaderMake
#                       [SHADERMAKE_OPTIONS_DXIL <string>]  -- same, only DXIL specific
#                       [SHADERMAKE_OPTIONS_SPIRV <string>] -- same, only SPIR-V specific
#                       [SHADER_MODEL <string>]             -- shader model n_n format (default: 6_5)
#                       [BYPRODUCTS_DXIL <list>]            -- generated files without paths, needed for
#                       [BYPRODUCTS_SPIRV <list>]             incremental static shader builds with Ninja
#                       [INCLUDES <list>]                   -- include paths
#                       [IGNORE_INCLUDES <list>])           -- list of included files for ShaderMake to ignore (e.g. c++)

function(ao_lab_compile_shaders)
    _ao_lab_reject_dx11_shader_arguments(${ARGN})
    set(options "")
    set(oneValueArgs
        SHADERMAKE_OPTIONS
        SHADERMAKE_OPTIONS_DXIL
        SHADERMAKE_OPTIONS_SPIRV
        COMPILER_OPTIONS        # deprecated
        COMPILER_OPTIONS_DXIL   # deprecated
        COMPILER_OPTIONS_SPIRV  # deprecated
        SHADER_MODEL
        CONFIG
        DXIL
        DXIL_SLANG
        FOLDER
        OUTPUT_FORMAT
        PROJECT_NAME
        SPIRV_DXC
        SPIRV_SLANG
        VULKAN_VERSION
        TARGET)
    set(multiValueArgs
        BYPRODUCTS_DXIL
        BYPRODUCTS_SPIRV
        SOURCES
        INCLUDES
        IGNORE_INCLUDES
        RELAXED_INCLUDES)       # deprecated
    cmake_parse_arguments(params "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT params_TARGET)
        message(FATAL_ERROR "ao_lab_compile_shaders: TARGET argument missing")
    endif()
    if (NOT params_CONFIG)
        message(FATAL_ERROR "ao_lab_compile_shaders: CONFIG argument missing")
    endif()
    if ((params_DXIL AND params_DXIL_SLANG) OR (params_SPIRV AND params_SPIRV_SLANG))
        message(FATAL_ERROR "ao_lab_compile_shaders: DXIL and DXIL_SLANG, or SPIRV and SPIRV_SLANG cannot be used together")
    endif()
    if (params_COMPILER_OPTIONS OR
        params_COMPILER_OPTIONS_DXIL OR params_COMPILER_OPTIONS_SPIRV)
        message(SEND_ERROR "ao_lab_compile_shaders: The COMPILER_OPTIONS[_platform] arguments "
                           "are deprecated, use SHADERMAKE_OPTIONS[_platform] instead")
    endif()
    if (params_RELAXED_INCLUDES)
        message(SEND_ERROR "ao_lab_compile_shaders: The RELAXED_INCLUDES argument "
                           "is deprecated, use IGNORE_INCLUDES instead")
    endif()

    if (params_VULKAN_VERSION)
        set(VULKAN_VERSION ${params_VULKAN_VERSION})
    else()
        set(VULKAN_VERSION 1.2)
    endif()

    if (NOT TARGET ${params_TARGET})
        # just add the source files to the project as documents, they are built by the script
        set_source_files_properties(${params_SOURCES} PROPERTIES VS_TOOL_OVERRIDE "None") 

        add_custom_target(${params_TARGET}
            DEPENDS ${SHADERMAKE_PATH}
            SOURCES ${params_SOURCES})
    endif()
	
	if (NOT params_SHADER_MODEL)
		set(params_SHADER_MODEL "6_5")
	endif()

    # AO Lab: inject include directories and default macros into the Visual Studio shader project
    # via VS_USER_PROPS so HLSL Tools / VC++ IntelliSense (for shared .h/.hlsli/.hlsl) resolve includes
    # without invoking MSBuild's FxCompile during builds.
    if (MSVC)
        set(_intellisense_includes "")
        foreach(_inc IN LISTS params_INCLUDES DONUT_SHADER_INCLUDE_DIR)
            file(TO_NATIVE_PATH "${_inc}" _inc_native)
            list(APPEND _intellisense_includes "${_inc_native}")
        endforeach()
        list(REMOVE_DUPLICATES _intellisense_includes)
        string(JOIN ";" _intellisense_includes_str ${_intellisense_includes})
        string(REPLACE "_" "." _vs_shader_model "${params_SHADER_MODEL}")

        set(_intellisense_props "${CMAKE_CURRENT_BINARY_DIR}/${params_TARGET}_intellisense.props")
        file(WRITE "${_intellisense_props}"
"<?xml version=\"1.0\" encoding=\"utf-8\"?>
<Project ToolsVersion=\"4.0\" xmlns=\"http://schemas.microsoft.com/developer/msbuild/2003\">
  <Import Project=\"$(UserRootDir)\\Microsoft.Cpp.$(Platform).user.props\" Condition=\"exists('$(UserRootDir)\\Microsoft.Cpp.$(Platform).user.props')\" Label=\"LocalAppDataPlatform\" />
  <PropertyGroup>
    <IncludePath>${_intellisense_includes_str};$(IncludePath)</IncludePath>
  </PropertyGroup>
  <ItemDefinitionGroup>
    <FxCompile>
      <AdditionalIncludeDirectories>${_intellisense_includes_str};%(AdditionalIncludeDirectories)</AdditionalIncludeDirectories>
      <PreprocessorDefinitions>TARGET_D3D12=1;MODE=2;SOURCE=1;XEGTAO_FP32=1;%(PreprocessorDefinitions)</PreprocessorDefinitions>
      <ShaderModel>${_vs_shader_model}</ShaderModel>
    </FxCompile>
  </ItemDefinitionGroup>
</Project>
")
        set_target_properties(${params_TARGET} PROPERTIES VS_USER_PROPS "${_intellisense_props}")
    endif()

    if ("${params_OUTPUT_FORMAT}" STREQUAL "HEADER")
        set(output_format_arg --headerBlob)
    elseif(("${params_OUTPUT_FORMAT}" STREQUAL "BINARY") OR ("${params_OUTPUT_FORMAT}" STREQUAL ""))
        set(output_format_arg --binaryBlob --outputExt .bin)
    else()
        message(FATAL_ERROR "ao_lab_compile_shaders: unsupported OUTPUT_FORMAT = '${params_OUTPUT_FORMAT}'")
    endif()

    if (params_PROJECT_NAME)
        set(project_name_arg --project "${params_PROJECT_NAME}")
    else()
        set(project_name_arg "")
    endif()

    separate_arguments(params_SHADERMAKE_OPTIONS       NATIVE_COMMAND "${params_SHADERMAKE_OPTIONS}")
    separate_arguments(params_SHADERMAKE_OPTIONS_DXIL  NATIVE_COMMAND "${params_SHADERMAKE_OPTIONS_DXIL}")
    separate_arguments(params_SHADERMAKE_OPTIONS_SPIRV NATIVE_COMMAND "${params_SHADERMAKE_OPTIONS_SPIRV}")

    
    set(include_dirs "")
    set(ignore_includes "")

    # Loop over each path and append it with '-I ' prefix
    foreach(include_dir ${DONUT_SHADER_INCLUDE_DIR})
        set(include_dirs ${include_dirs} -I "${include_dir}")
    endforeach()
    
	foreach(include_dir ${params_INCLUDES})
		set(include_dirs ${include_dirs} -I "${include_dir}")
	endforeach()    

    foreach(include_file ${params_IGNORE_INCLUDES})
        set(ignore_includes ${ignore_includes} --relaxedInclude "${include_file}")
    endforeach()

    # Lets shader configs add the DXR cluster variants that cluster_args.hlsli describes.
    set(dxil_defines "")
    if (NVRHI_D3D12_WITH_DXRCLUSTER)
        set(dxil_defines -D NVRHI_D3D12_WITH_DXRCLUSTER=1)
    endif()

    if (params_DXIL AND DONUT_WITH_DX12)
        if (NOT EXISTS "${SHADERMAKE_DXC_PATH}")
            message(FATAL_ERROR "ao_lab_compile_shaders: DXC not found -- please set SHADERMAKE_DXC_PATH to the full path to the DXC binary")
        endif()
        
        set(compilerCommand ${SHADERMAKE_PATH}
           --config ${params_CONFIG}
           --out ${params_DXIL}
           --platform DXIL
           ${output_format_arg}
           ${include_dirs}
           ${ignore_includes}
           -D TARGET_D3D12
           ${dxil_defines}
           --compiler "${SHADERMAKE_DXC_PATH}"
           --shaderModel ${params_SHADER_MODEL}
           ${project_name_arg})

        list(APPEND compilerCommand ${params_SHADERMAKE_OPTIONS})
        list(APPEND compilerCommand ${params_SHADERMAKE_OPTIONS_DXIL})
        list(APPEND compilerCommand $<$<CONFIG:Debug>:--embedPDB> $<$<CONFIG:Debug>:--optimization=0>)  # AO Lab
        _ao_lab_export_shadermake_args(${params_TARGET} dxil "${compilerCommand}")                         # AO Lab

        if ("${params_BYPRODUCTS_DXIL}" STREQUAL "")
            add_custom_command(TARGET ${params_TARGET} PRE_BUILD COMMAND ${compilerCommand})
        else()
            set(byproducts_with_paths "")
            foreach(relative_path IN LISTS params_BYPRODUCTS_DXIL)
                list(APPEND byproducts_with_paths "${params_DXIL}/${relative_path}")
            endforeach()
            
            add_custom_command(TARGET ${params_TARGET} PRE_BUILD COMMAND ${compilerCommand} BYPRODUCTS "${byproducts_with_paths}")
        endif()
    endif()

    if (params_DXIL_SLANG AND DONUT_WITH_DX12)
        if (NOT EXISTS "${SHADERMAKE_SLANG_PATH}")
            message(FATAL_ERROR "ao_lab_compile_shaders: Slang not found --- please set SHADERMAKE_SLANG_PATH to the full path to the Slang executable")
        endif()
        
        set(compilerCommand ${SHADERMAKE_PATH}
           --config ${params_CONFIG}
           --out ${params_DXIL_SLANG}
           --platform DXIL
           ${output_format_arg}
           ${include_dirs}
           ${ignore_includes}
           -D TARGET_D3D12
           ${dxil_defines}
           --compiler "${SHADERMAKE_SLANG_PATH}"
           --slang
           --shaderModel ${params_SHADER_MODEL}
           ${project_name_arg})

        list(APPEND compilerCommand ${params_SHADERMAKE_OPTIONS})
        list(APPEND compilerCommand ${params_SHADERMAKE_OPTIONS_DXIL})

        if ("${params_BYPRODUCTS_DXIL}" STREQUAL "")
            add_custom_command(TARGET ${params_TARGET} PRE_BUILD COMMAND ${compilerCommand})
        else()
            set(byproducts_with_paths "")
            foreach(relative_path IN LISTS params_BYPRODUCTS_DXIL)
                list(APPEND byproducts_with_paths "${params_DXIL_SLANG}/${relative_path}")
            endforeach()
            
            add_custom_command(TARGET ${params_TARGET} PRE_BUILD COMMAND ${compilerCommand} BYPRODUCTS "${byproducts_with_paths}")
        endif()
    endif()

    if (params_SPIRV_DXC AND DONUT_WITH_VULKAN)
        if (NOT EXISTS "${SHADERMAKE_DXC_VK_PATH}")
            message(FATAL_ERROR "ao_lab_compile_shaders: DXC not found -- please set SHADERMAKE_DXC_VK_PATH to the full path to the DXC binary")
        endif()
        
        set(compilerCommand ${SHADERMAKE_PATH}
           --config ${params_CONFIG}
           --out ${params_SPIRV_DXC}
           --platform SPIRV
           ${output_format_arg}
           ${include_dirs}
           ${ignore_includes}
           -D SPIRV
           -D TARGET_VULKAN
           --compiler "${SHADERMAKE_DXC_VK_PATH}"
           ${NVRHI_DEFAULT_VK_REGISTER_OFFSETS}
           --vulkanVersion ${VULKAN_VERSION}
           --shaderModel ${params_SHADER_MODEL}
           ${project_name_arg})

        list(APPEND compilerCommand ${params_SHADERMAKE_OPTIONS})
        list(APPEND compilerCommand ${params_SHADERMAKE_OPTIONS_SPIRV})
        list(APPEND compilerCommand $<$<CONFIG:Debug>:--optimization=0>)                                   # AO Lab
        _ao_lab_export_shadermake_args(${params_TARGET} spirv "${compilerCommand}")                        # AO Lab

        if ("${params_BYPRODUCTS_SPIRV}" STREQUAL "")
            add_custom_command(TARGET ${params_TARGET} PRE_BUILD COMMAND ${compilerCommand})
        else()
            set(byproducts_with_paths "")
            foreach(relative_path IN LISTS params_BYPRODUCTS_SPIRV)
                list(APPEND byproducts_with_paths "${params_SPIRV_DXC}/${relative_path}")
            endforeach()

            add_custom_command(TARGET ${params_TARGET} PRE_BUILD COMMAND ${compilerCommand} BYPRODUCTS "${byproducts_with_paths}")
        endif()
    endif()

    if (params_SPIRV_SLANG AND DONUT_WITH_VULKAN)
        if (NOT EXISTS "${SHADERMAKE_SLANG_PATH}")
            message(FATAL_ERROR "ao_lab_compile_shaders: Slang compiler not found --- please set SHADERMAKE_SLANG_PATH to the full path to the Slang executable")
        endif()
        
        set(compilerCommand ${SHADERMAKE_PATH}
           --config ${params_CONFIG}
           --out ${params_SPIRV_SLANG}
           --platform SPIRV
           ${output_format_arg}
           ${include_dirs}
           ${ignore_includes}
           -D SPIRV
           -D TARGET_VULKAN
           --compiler "${SHADERMAKE_SLANG_PATH}"
           --slang
           ${NVRHI_DEFAULT_VK_REGISTER_OFFSETS}
           --vulkanVersion ${VULKAN_VERSION}
           --shaderModel ${params_SHADER_MODEL}
           ${project_name_arg})

        list(APPEND compilerCommand ${params_SHADERMAKE_OPTIONS})
        list(APPEND compilerCommand ${params_SHADERMAKE_OPTIONS_SPIRV})

        if ("${params_BYPRODUCTS_SPIRV}" STREQUAL "")
            add_custom_command(TARGET ${params_TARGET} PRE_BUILD COMMAND ${compilerCommand})
        else()
            set(byproducts_with_paths "")
            foreach(relative_path IN LISTS params_BYPRODUCTS_SPIRV)
                list(APPEND byproducts_with_paths "${params_SPIRV_SLANG}/${relative_path}")
            endforeach()

            add_custom_command(TARGET ${params_TARGET} PRE_BUILD COMMAND ${compilerCommand} BYPRODUCTS "${byproducts_with_paths}")
        endif()
    endif()

    if(params_FOLDER)
        set_target_properties(${params_TARGET} PROPERTIES FOLDER ${params_FOLDER})
    endif()
    
    if(SHADERMAKE_TOOL)
        add_dependencies(${params_TARGET} ShaderMake)
    endif()

endfunction()
