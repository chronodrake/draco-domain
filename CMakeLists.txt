cmake_minimum_required(VERSION 3.25)
project(DragonRenderer LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan 1.3 REQUIRED COMPONENTS glslc)
find_package(SDL3 CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(meshoptimizer CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_path(TINYGLTF_INCLUDE_DIR tiny_gltf.h REQUIRED)
find_path(STB_INCLUDE_DIR stb_image_write.h REQUIRED)
find_path(GLM_INCLUDE_DIR glm/glm.hpp HINTS "$ENV{VULKAN_SDK}/Include" REQUIRED)
find_path(VMA_INCLUDE_DIR vma/vk_mem_alloc.h HINTS "$ENV{VULKAN_SDK}/Include" REQUIRED)
find_path(REFLECT_DIR spirv_reflect.c HINTS "$ENV{VULKAN_SDK}/Source/SPIRV-Reflect" REQUIRED)

find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(OUTPUT "${generated}/parameters.hpp" "${generated}/parameters.glsl"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tools/generateParameters.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/assets/parameters.json" "${generated}"
    DEPENDS tools/generateParameters.py assets/parameters.json VERBATIM)
add_custom_target(dragonParameters DEPENDS "${generated}/parameters.hpp" "${generated}/parameters.glsl")

add_library(dragonCore
    src/data/scene.cpp src/data/package.cpp src/data/gltf.cpp src/data/mesh.cpp src/data/physics.cpp
    src/inference/network.cpp src/inference/onnx.cpp src/foundation/external.cpp
    src/techniques/recipe.cpp src/foundation/graph.cpp
    src/foundation/device.cpp src/foundation/swapchain.cpp
    src/foundation/resources.cpp src/foundation/transfer.cpp src/foundation/pipelines.cpp
    src/foundation/overlay.cpp src/foundation/recorders.cpp src/foundation/rayTracing.cpp src/foundation/frame.cpp
    "${REFLECT_DIR}/spirv_reflect.c")
add_dependencies(dragonCore dragonParameters)
target_include_directories(dragonCore PUBLIC "${generated}" src "${GLM_INCLUDE_DIR}"
    PRIVATE "${STB_INCLUDE_DIR}" "${TINYGLTF_INCLUDE_DIR}" "${VMA_INCLUDE_DIR}" "${REFLECT_DIR}")
target_link_libraries(dragonCore PUBLIC SDL3::SDL3 imgui::imgui PRIVATE
    bcrypt Vulkan::Vulkan meshoptimizer::meshoptimizer nlohmann_json::nlohmann_json)

set(DRAGON_ONNX_INCLUDE "" CACHE PATH "Directory containing the ONNX Runtime C API headers")
set(DRAGON_ONNX_BIN "" CACHE PATH "Directory containing the ONNX Runtime and DirectML DLLs")
if(DRAGON_ONNX_INCLUDE)
    target_compile_definitions(dragonCore PRIVATE DRAGON_WITH_ONNX)
    target_include_directories(dragonCore PRIVATE "${DRAGON_ONNX_INCLUDE}")
endif()

set(DRAGON_CUDA_INCLUDE "" CACHE PATH "CUDA driver API include directory")
set(DRAGON_CUDA_LIBRARY "" CACHE FILEPATH "CUDA driver import library")
set(DRAGON_NVRTC "" CACHE FILEPATH "NVRTC compiler DLL")
if(DRAGON_CUDA_INCLUDE AND DRAGON_CUDA_LIBRARY AND DRAGON_NVRTC)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    target_compile_definitions(dragonCore PRIVATE DRAGON_WITH_CUDA)
    target_include_directories(dragonCore PRIVATE "${DRAGON_CUDA_INCLUDE}")
    target_link_libraries(dragonCore PRIVATE "${DRAGON_CUDA_LIBRARY}" delayimp)
    set(kernel "${CMAKE_CURRENT_BINARY_DIR}/shaders/bake.ptx")
    add_custom_command(OUTPUT "${kernel}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tools/compileCuda.py" "${DRAGON_NVRTC}"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/bake.cu" "${kernel}"
        DEPENDS shaders/bake.cu tools/compileCuda.py VERBATIM)
    list(APPEND compiledShaders "${kernel}")
endif()

file(GLOB shaderIncludes CONFIGURE_DEPENDS shaders/*.glsl)
file(GLOB shaders CONFIGURE_DEPENDS shaders/*.vert shaders/*.frag shaders/*.comp
    shaders/*.rgen shaders/*.rchit shaders/*.rahit shaders/*.rmiss)
foreach(shader IN LISTS shaders)
    get_filename_component(name "${shader}" NAME)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/shaders/${name}.spv")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND Vulkan::glslc --target-env=vulkan1.3 -O "-I${CMAKE_CURRENT_SOURCE_DIR}/shaders" "-I${generated}" "${shader}" -o "${output}"
        DEPENDS "${shader}" ${shaderIncludes} "${generated}/parameters.glsl" VERBATIM)
    list(APPEND compiledShaders "${output}")
endforeach()
add_custom_target(dragonShaders DEPENDS ${compiledShaders})
add_dependencies(dragonShaders dragonParameters)

add_executable(dragon src/app/main.cpp src/app/options.cpp src/app/runner.cpp src/app/viewer.cpp src/app/panel.cpp)
target_link_libraries(dragon PRIVATE dragonCore nlohmann_json::nlohmann_json)
if(DRAGON_CUDA_INCLUDE AND DRAGON_CUDA_LIBRARY AND DRAGON_NVRTC)
    target_link_options(dragon PRIVATE /DELAYLOAD:nvcuda.dll)
endif()
target_include_directories(dragon PRIVATE "${STB_INCLUDE_DIR}")
add_dependencies(dragon dragonShaders)
if(DRAGON_ONNX_BIN)
    file(GLOB runtimeLibraries CONFIGURE_DEPENDS "${DRAGON_ONNX_BIN}/onnxruntime*.dll" "${DRAGON_ONNX_BIN}/DirectML.dll")
    foreach(library IN LISTS runtimeLibraries)
        add_custom_command(TARGET dragon POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${library}" "$<TARGET_FILE_DIR:dragon>")
    endforeach()
endif()
add_custom_target(dragonAssets
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders" "$<TARGET_FILE_DIR:dragon>/programs"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/assets" "$<TARGET_FILE_DIR:dragon>/assets" VERBATIM)
add_dependencies(dragonAssets dragonShaders)
add_dependencies(dragon dragonAssets)
if(MSVC)
    target_compile_options(dragonCore PRIVATE /utf-8 /bigobj)
    target_compile_options(dragon PRIVATE /utf-8)
endif()
add_executable(dragonCook tools/cook.cpp)
target_link_libraries(dragonCook PRIVATE dragonCore)
if(MSVC)
    target_compile_options(dragonCook PRIVATE /utf-8)
endif()
include(CTest)
if(BUILD_TESTING)
    add_executable(graphTests tests/graph.cpp src/foundation/graph.cpp)
    target_include_directories(graphTests PRIVATE src)
    if(MSVC)
        target_compile_options(graphTests PRIVATE /utf-8)
    endif()
    add_test(NAME frameGraph COMMAND graphTests)
    add_executable(physicsTests tests/physics.cpp src/data/physics.cpp)
    target_include_directories(physicsTests PRIVATE src "${GLM_INCLUDE_DIR}")
    if(MSVC)
        target_compile_options(physicsTests PRIVATE /utf-8)
    endif()
    add_test(NAME physicsWorld COMMAND physicsTests)
    option(DRAGON_GPU_TESTS "Run GPU image tests with Python, Pillow and NumPy" OFF)
    if(DRAGON_GPU_TESTS)
        add_test(NAME rendererImages COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/render.py"
            "$<TARGET_FILE:dragon>" "$<TARGET_FILE:dragonCook>")
        set_tests_properties(rendererImages PROPERTIES ENVIRONMENT "VK_LAYER_VALIDATE_SYNC=1" TIMEOUT 90)
    endif()
endif()
