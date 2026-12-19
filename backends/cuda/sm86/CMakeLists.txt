# CUDA SM 8.6 Backend
# This is included when LION_ENABLE_CUDA is ON

add_library(lion_cuda_sm86 STATIC
    cuda_ops.cu
    q6_k_output.cu
)

target_include_directories(lion_cuda_sm86
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include/lion>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_features(lion_cuda_sm86 PUBLIC cxx_std_20)

set_target_properties(lion_cuda_sm86 PROPERTIES
    CUDA_ARCHITECTURES 86-real
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
    CXX_EXTENSIONS OFF
)

# Link against CUDA runtime
target_link_libraries(lion_cuda_sm86 PUBLIC CUDA::cudart)

# Tests
if(BUILD_TESTING)
    add_executable(cuda_ops_tests
        tests/cuda_ops_test.cu
    )
    target_link_libraries(cuda_ops_tests PRIVATE lion_cuda_sm86 GTest::gtest_main)
    set_target_properties(cuda_ops_tests PROPERTIES
        CUDA_ARCHITECTURES 86-real
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CXX_EXTENSIONS OFF
    )
    include(GoogleTest)
    gtest_discover_tests(cuda_ops_tests)

    add_executable(cuda_gemm_test
        tests/cuda_gemm_test.cu
    )
    target_link_libraries(cuda_gemm_test PRIVATE lion_cuda_sm86 GTest::gtest_main)
    set_target_properties(cuda_gemm_test PROPERTIES
        CUDA_ARCHITECTURES 86-real
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CXX_EXTENSIONS OFF
    )
    gtest_discover_tests(cuda_gemm_test)

    add_executable(cuda_q6_k_output_test tests/cuda_q6_k_output_test.cu)
    target_include_directories(cuda_q6_k_output_test PRIVATE ${PROJECT_SOURCE_DIR}/engine/include)
    target_link_libraries(cuda_q6_k_output_test PRIVATE lion_cuda_sm86 GTest::gtest_main)
    if(LION_QWEN3_4B_MODEL)
        target_compile_definitions(cuda_q6_k_output_test PRIVATE LION_QWEN3_4B_MODEL_TEST=1)
    endif()
    set_target_properties(cuda_q6_k_output_test PROPERTIES
        CUDA_ARCHITECTURES 86-real
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CXX_EXTENSIONS OFF
    )
    if(LION_QWEN3_4B_MODEL)
        gtest_discover_tests(cuda_q6_k_output_test PROPERTIES
            ENVIRONMENT "LION_QWEN3_4B_MODEL=${LION_QWEN3_4B_MODEL}")
    else()
        gtest_discover_tests(cuda_q6_k_output_test)
    endif()
endif()
