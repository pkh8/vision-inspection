cmake_minimum_required(VERSION 3.20)

project(VisionInspection)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/utf-8)
endif()

find_package(OpenCV REQUIRED)

add_executable(
    VisionInspection
    src/main.cpp
    src/ImageLoader.cpp
    src/ImagePreProcessor.cpp
    src/Inspection.cpp
    src/DefectDetector.cpp
    src/InspectionVisualizer.cpp
    src/BatchInspectionRunner.cpp
    src/RoiExtractor.cpp
    src/RoiGeometry.cpp
    src/ConfigLoader.cpp
    src/OnnxInspector.cpp

    include/ImageLoader.h
    include/ImagePreProcessor.h
    include/Inspection.h
    include/InspectionConfig.h
    include/InspectionResult.h
    include/DefectDetector.h
    include/InspectionVisualizer.h
    include/BatchConfig.h
    include/BatchInspectionRunner.h
    include/RoiExtractor.h
    include/RoiGeometry.h
    include/CsvUtil.h
    include/ConfigLoader.h
    include/IInspector.h
    include/OnnxConfig.h
    include/OnnxInspector.h
)

target_include_directories(
    VisionInspection
    PRIVATE include
)

target_link_libraries(
    VisionInspection
    PRIVATE ${OpenCV_LIBS}
)

# 선택적 ONNX Runtime (CPU / CUDA) 연동
set(ORT_ROOT "" CACHE PATH "Path to ONNX Runtime directory containing include/ and lib/")
if(NOT ORT_ROOT)
    foreach(candidate
        "K:/Project/AIAgent/onnxruntime-gpu/onnxruntime-gpu"
        "K:/Project/AIAgent/onnxruntime-gpu"
    )
        if(EXISTS "${candidate}/include/onnxruntime_cxx_api.h")
            set(ORT_ROOT "${candidate}")
            break()
        endif()
    endforeach()
endif()

if(ORT_ROOT AND EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
    message(STATUS "ONNX Runtime found: ${ORT_ROOT}")
    target_sources(VisionInspection PRIVATE src/OrtInspector.cpp include/OrtInspector.h)
    target_include_directories(VisionInspection PRIVATE "${ORT_ROOT}/include")
    target_link_libraries(VisionInspection PRIVATE "${ORT_ROOT}/lib/onnxruntime.lib")
    target_compile_definitions(VisionInspection PRIVATE VISION_HAS_ONNXRUNTIME=1)

    if(MSVC AND WIN32)
        target_link_options(VisionInspection PRIVATE /DELAYLOAD:onnxruntime.dll)
        target_link_libraries(VisionInspection PRIVATE delayimp.lib)
    endif()

    if(WIN32)
        file(GLOB ORT_DLLS "${ORT_ROOT}/lib/onnxruntime*.dll")
        foreach(ort_dll ${ORT_DLLS})
            add_custom_command(TARGET VisionInspection POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ort_dll}"
                    $<TARGET_FILE_DIR:VisionInspection>
            )
        endforeach()
    endif()
else()
    message(STATUS "ONNX Runtime not found - building with OpenCV DNN only.")
endif()

if(WIN32)
    add_custom_command(TARGET VisionInspection POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:VisionInspection>
            $<TARGET_FILE_DIR:VisionInspection>
        COMMAND_EXPAND_LISTS
    )
endif()
