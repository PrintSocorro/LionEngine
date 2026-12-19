cmake_minimum_required(VERSION 3.24)
project(LionEngine VERSION 0.1.0 LANGUAGES CXX)

option(LION_ENABLE_CUDA "Compile the CUDA SM 8.6 backend and smoke test" OFF)
option(LION_BUILD_SERVER "Build the opt-in local HTTP API server" OFF)
option(LION_BUILD_API_TESTS "Build the local API tests without external test dependencies" ON)
option(LION_ENABLE_DESKTOP "Build the optional Qt 6 desktop UI when Qt is available" ON)
include(CTest)
if(LION_ENABLE_CUDA)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

add_executable(lion_cli apps/cli/main.cpp)
set_target_properties(lion_cli PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(lion_cli PRIVATE cxx_std_20)

add_library(lion_tensor STATIC engine/tensor/tensor.cpp)
target_include_directories(lion_tensor PUBLIC engine/include)
target_compile_features(lion_tensor PUBLIC cxx_std_20)
set_target_properties(lion_tensor PROPERTIES CXX_EXTENSIONS OFF)

add_library(lion_gguf STATIC engine/loader/gguf.cpp)
target_include_directories(lion_gguf PUBLIC engine/include)
target_compile_features(lion_gguf PUBLIC cxx_std_20)
set_target_properties(lion_gguf PROPERTIES CXX_EXTENSIONS OFF)

add_library(lion_qwen3_weights STATIC architectures/qwen3/weights.cpp)
target_link_libraries(lion_qwen3_weights PUBLIC lion_tensor PRIVATE lion_gguf lion_quantization)
set_target_properties(lion_qwen3_weights PROPERTIES CXX_EXTENSIONS OFF)

add_library(lion_tokenizer STATIC
    engine/tokenizer/tokenizer.cpp
    engine/tokenizer/qwen3_text.cpp
)
if(WIN32)
    target_link_libraries(lion_tokenizer PRIVATE Normaliz)
endif()
target_include_directories(lion_tokenizer PUBLIC engine/include)
target_compile_features(lion_tokenizer PUBLIC cxx_std_20)
set_target_properties(lion_tokenizer PROPERTIES CXX_EXTENSIONS OFF)

add_library(lion_cpu_ops STATIC
    backends/cpu/cpu_ops.cpp
    backends/cpu/cpu_activations.cpp
)
target_include_directories(lion_cpu_ops PUBLIC engine/include)
target_compile_features(lion_cpu_ops PUBLIC cxx_std_20)
set_target_properties(lion_cpu_ops PROPERTIES CXX_EXTENSIONS OFF)

add_library(lion_sampler STATIC
    engine/sampling/sampler.cpp
)
target_include_directories(lion_sampler PUBLIC engine/include)
target_compile_features(lion_sampler PUBLIC cxx_std_20)
set_target_properties(lion_sampler PROPERTIES CXX_EXTENSIONS OFF)

add_library(lion_qwen3_attention STATIC
    architectures/qwen3/attention.cpp
)
target_include_directories(lion_qwen3_attention PUBLIC engine/include)
target_compile_features(lion_qwen3_attention PUBLIC cxx_std_20)
set_target_properties(lion_qwen3_attention PROPERTIES CXX_EXTENSIONS OFF)

add_library(lion_qwen3_forward STATIC architectures/qwen3/forward.cpp architectures/qwen3/moe_router.cpp)
target_link_libraries(lion_qwen3_forward
    PUBLIC lion_qwen3_weights lion_qwen3_attention lion_tokenizer
    PRIVATE lion_cpu_ops)
set_target_properties(lion_qwen3_forward PROPERTIES CXX_EXTENSIONS OFF)

if(WIN32)
    add_library(lion_runtime STATIC engine/runtime/generation.cpp)
    target_link_libraries(lion_runtime PUBLIC lion_qwen3_forward lion_sampler)
    set_target_properties(lion_runtime PROPERTIES CXX_EXTENSIONS OFF)

    target_sources(lion_cli PRIVATE apps/cli/qwen3_generate.cpp)
    target_link_libraries(lion_cli PRIVATE lion_runtime psapi)
endif()

add_library(lion_quantization STATIC
    engine/quantization/q8_0.cpp
    engine/quantization/q4_k.cpp
    engine/quantization/q6_k.cpp
)
target_include_directories(lion_quantization PUBLIC engine/include)
target_compile_features(lion_quantization PUBLIC cxx_std_20)
set_target_properties(lion_quantization PROPERTIES CXX_EXTENSIONS OFF)

add_library(lion_qwen3_projection STATIC backends/cpu/qwen3_projection.cpp)
target_link_libraries(lion_qwen3_projection PUBLIC lion_qwen3_weights)
target_include_directories(lion_qwen3_projection PUBLIC engine/include)
target_compile_features(lion_qwen3_projection PUBLIC cxx_std_20)
set_target_properties(lion_qwen3_projection PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(lion_qwen3_forward PUBLIC lion_qwen3_projection)

if(BUILD_TESTING)
    add_executable(logit_dump_test tests/cli/logit_dump_test.cpp)
    target_compile_features(logit_dump_test PRIVATE cxx_std_20)
    add_test(NAME logit_dump_synthetic COMMAND logit_dump_test)
    add_executable(token_id_trace_test tests/cli/token_id_trace_test.cpp)
    target_compile_features(token_id_trace_test PRIVATE cxx_std_20)
    set_target_properties(token_id_trace_test PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME token_id_trace_synthetic COMMAND token_id_trace_test)
    find_package(GTest 1.14 CONFIG QUIET)
    if(NOT TARGET GTest::gtest_main)
        include(FetchContent)
        set(gtest_force_shared_crt ON)
        set(INSTALL_GTEST OFF)
        FetchContent_Declare(googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG f8d7d77c06936315286eb55f8de22cd23c188571
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(cpu_ops_tests
        tests/cpu_ops/cpu_ops_test.cpp
        tests/cpu_ops/cpu_activations_test.cpp
    )
    target_link_libraries(cpu_ops_tests PRIVATE lion_cpu_ops GTest::gtest_main)
    set_target_properties(cpu_ops_tests PROPERTIES CXX_EXTENSIONS OFF)
    include(GoogleTest)
    gtest_discover_tests(cpu_ops_tests)

    add_executable(sampler_tests
        tests/sampler/sampler_test.cpp
    )
    target_link_libraries(sampler_tests PRIVATE lion_sampler GTest::gtest_main)
    set_target_properties(sampler_tests PROPERTIES CXX_EXTENSIONS OFF)
    gtest_discover_tests(sampler_tests)

    add_executable(tensor_tests tests/tensor/tensor_tests.cpp)
    target_link_libraries(tensor_tests PRIVATE lion_tensor)
    set_target_properties(tensor_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME tensor_fp32 COMMAND tensor_tests)

    add_executable(q8_0_tests tests/quantization/q8_0_tests.cpp)
    target_link_libraries(q8_0_tests PRIVATE lion_quantization)
    set_target_properties(q8_0_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME quantization_q8_0 COMMAND q8_0_tests)

    add_executable(q4_k_tests tests/quantization/q4_k_tests.cpp)
    target_link_libraries(q4_k_tests PRIVATE lion_quantization)
    set_target_properties(q4_k_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME quantization_q4_k COMMAND q4_k_tests)

    add_executable(q6_k_tests tests/quantization/q6_k_tests.cpp)
    target_link_libraries(q6_k_tests PRIVATE lion_quantization)
    set_target_properties(q6_k_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME quantization_q6_k COMMAND q6_k_tests)

    add_executable(gguf_tests tests/gguf/gguf_tests.cpp)
    target_link_libraries(gguf_tests PRIVATE lion_gguf)
    set_target_properties(gguf_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME gguf_header_metadata COMMAND gguf_tests)

    if(WIN32)
        add_executable(qwen3_weights_tests tests/qwen3/weights_test.cpp)
        target_link_libraries(qwen3_weights_tests PRIVATE lion_qwen3_weights lion_gguf)
        set_target_properties(qwen3_weights_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME qwen3_weights_synthetic COMMAND qwen3_weights_tests)

        add_executable(qwen3_moe_layout_tests tests/qwen3/moe_layout_test.cpp)
        target_link_libraries(qwen3_moe_layout_tests PRIVATE lion_qwen3_weights lion_gguf)
        set_target_properties(qwen3_moe_layout_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME qwen3_moe_layout COMMAND qwen3_moe_layout_tests)

        add_executable(qwen3_projection_tests tests/qwen3/projection_test.cpp)
        target_link_libraries(qwen3_projection_tests PRIVATE lion_qwen3_projection)
        set_target_properties(qwen3_projection_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME qwen3_projection_synthetic COMMAND qwen3_projection_tests)

        add_executable(qwen3_moe_forward_tests tests/qwen3/moe_forward_test.cpp)
        target_link_libraries(qwen3_moe_forward_tests PRIVATE lion_qwen3_forward)
        set_target_properties(qwen3_moe_forward_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME qwen3_moe_forward_synthetic COMMAND qwen3_moe_forward_tests)

        add_executable(qwen3_moe_router_tests tests/qwen3/moe_router_test.cpp architectures/qwen3/moe_router.cpp)
        target_include_directories(qwen3_moe_router_tests PRIVATE engine/include)
        target_compile_features(qwen3_moe_router_tests PRIVATE cxx_std_20)
        set_target_properties(qwen3_moe_router_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME qwen3_moe_router_synthetic COMMAND qwen3_moe_router_tests)
    endif()

    add_executable(tokenizer_tests tests/tokenizer/test_tokenizer.cpp)
    target_link_libraries(tokenizer_tests PRIVATE lion_tokenizer)
    set_target_properties(tokenizer_tests PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(tokenizer_tests PRIVATE /utf-8)
    endif()
    add_test(
        NAME tokenizer_bpe_synthetic
        COMMAND tokenizer_tests tests/tokenizer/fixtures
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    add_executable(qwen3_attention_tests
        tests/qwen3/attention_test.cpp
    )
    target_link_libraries(qwen3_attention_tests PRIVATE lion_qwen3_attention lion_cpu_ops GTest::gtest_main)
    set_target_properties(qwen3_attention_tests PROPERTIES CXX_EXTENSIONS OFF)
    gtest_discover_tests(qwen3_attention_tests)
    foreach(op IN ITEMS softmax pv)
        add_executable(qwen3_${op}_x64_test tests/qwen3/${op}_x64_test.cpp)
        target_include_directories(qwen3_${op}_x64_test PRIVATE architectures/qwen3)
        target_link_libraries(qwen3_${op}_x64_test PRIVATE lion_qwen3_attention)
        add_test(NAME qwen3_${op}_x64 COMMAND qwen3_${op}_x64_test)
    endforeach()

    set(LION_QWEN3_TOKENIZER_CACHE "" CACHE PATH "Directory containing the pinned Qwen3 tokenizer vocabulary and merges")
    if(WIN32 AND LION_QWEN3_TOKENIZER_CACHE)
        add_test(
            NAME tokenizer_qwen3_reference
            COMMAND tokenizer_tests tests/tokenizer/fixtures "${LION_QWEN3_TOKENIZER_CACHE}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
    endif()

    if(WIN32)
        add_executable(qwen3_forward_tests tests/qwen3/forward_test.cpp)
        target_link_libraries(qwen3_forward_tests PRIVATE lion_qwen3_forward lion_sampler)
        if(LION_ENABLE_CUDA)
            target_compile_definitions(qwen3_forward_tests PRIVATE LION_QWEN3_TEST_CUDA=1)
            target_link_libraries(qwen3_forward_tests PRIVATE CUDA::cudart)
        endif()
        set_target_properties(qwen3_forward_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME qwen3_forward_synthetic COMMAND qwen3_forward_tests)
        if(NOT LION_ENABLE_CUDA)
            add_test(NAME qwen3_rejects_cuda_backend COMMAND qwen3_forward_tests --expect-no-cuda)
        endif()

        set(LION_QWEN3_MODEL "" CACHE FILEPATH "Pinned Qwen3 GGUF for the forward reference test")
        set(LION_QWEN3_FORWARD_REFERENCE "" CACHE PATH "Directory containing the pinned Qwen3 CPU logits")
        add_executable(generation_tests tests/runtime/generation_test.cpp)
        target_link_libraries(generation_tests PRIVATE lion_runtime)
        set_target_properties(generation_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME generation_contract COMMAND generation_tests
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/tokenizer/fixtures")
        set(LION_QWEN3_4B_MODEL "" CACHE FILEPATH "Optional pinned Qwen3-4B Q4_K_M GGUF")
        set(LION_QWEN3_4B_ORACLE_DIR "" CACHE PATH "Optional fixed Qwen3-4B oracle TSV/F32 directory")
        if(LION_QWEN3_4B_MODEL AND LION_QWEN3_TOKENIZER_CACHE)
            add_test(NAME generation_qwen3_4b COMMAND generation_tests --4b
                "${LION_QWEN3_4B_MODEL}" "${LION_QWEN3_TOKENIZER_CACHE}")
            set_tests_properties(generation_qwen3_4b PROPERTIES RUN_SERIAL TRUE)
            option(LION_TEST_QWEN3_4B_LONG "Run the slow 257-token Qwen3-4B CPU regression" OFF)
            if(LION_TEST_QWEN3_4B_LONG)
                add_test(NAME generation_qwen3_4b_long COMMAND generation_tests --4b-long
                    "${LION_QWEN3_4B_MODEL}" "${LION_QWEN3_TOKENIZER_CACHE}")
                set_tests_properties(generation_qwen3_4b_long PROPERTIES RUN_SERIAL TRUE TIMEOUT 7200)
            endif()
        endif()
        if(LION_QWEN3_MODEL AND LION_QWEN3_TOKENIZER_CACHE)
            add_test(NAME generation_qwen3_reference COMMAND generation_tests
                "${LION_QWEN3_MODEL}" "${LION_QWEN3_TOKENIZER_CACHE}")
            set_tests_properties(generation_qwen3_reference PROPERTIES RUN_SERIAL TRUE)
        endif()
        if(LION_QWEN3_MODEL AND LION_QWEN3_FORWARD_REFERENCE AND LION_QWEN3_TOKENIZER_CACHE)
            add_test(NAME qwen3_forward_reference COMMAND qwen3_forward_tests
                "${LION_QWEN3_MODEL}" "${LION_QWEN3_FORWARD_REFERENCE}"
                "${CMAKE_CURRENT_BINARY_DIR}/qwen3-forward-reference" "${LION_QWEN3_TOKENIZER_CACHE}")
            set_tests_properties(qwen3_forward_reference PROPERTIES RUN_SERIAL TRUE)
        endif()
    endif()

    add_test(NAME smoke_cpu COMMAND lion_cli --self-test)
    add_test(NAME cli_version COMMAND lion_cli --version)
    set_tests_properties(cli_version PROPERTIES PASS_REGULAR_EXPRESSION "LionEngine 0\\.1\\.0")
    add_test(NAME cli_preflight_help COMMAND lion_cli --help)
    set_tests_properties(cli_preflight_help PROPERTIES PASS_REGULAR_EXPRESSION "--preflight-only")
    add_test(NAME cli_preflight_dispatch COMMAND lion_cli --preflight-only missing-model.gguf missing-tokenizer-dir)
    set_tests_properties(cli_preflight_dispatch PROPERTIES PASS_REGULAR_EXPRESSION "Qwen3 preflight failed")
    add_test(NAME cli_unknown_option COMMAND lion_cli --invalid)
    set_tests_properties(cli_unknown_option PROPERTIES WILL_FAIL TRUE)

    if(LION_ENABLE_CUDA)
        if(TARGET qwen3_forward_tests)
            add_test(NAME qwen3_cuda_synthetic COMMAND qwen3_forward_tests --cuda)
            if(LION_QWEN3_MODEL)
                add_test(NAME qwen3_cuda_reference COMMAND qwen3_forward_tests --cuda "${LION_QWEN3_MODEL}")
                set_tests_properties(qwen3_cuda_reference PROPERTIES RUN_SERIAL TRUE)
            endif()
            if(LION_QWEN3_4B_MODEL AND LION_QWEN3_4B_ORACLE_DIR)
                add_test(NAME qwen3_compact_cuda_oracle COMMAND qwen3_forward_tests
                    --compact-cuda "${LION_QWEN3_4B_MODEL}" "${LION_QWEN3_4B_ORACLE_DIR}"
                    "${CMAKE_CURRENT_BINARY_DIR}/qwen3-compact-cuda-oracle")
                set_tests_properties(qwen3_compact_cuda_oracle PROPERTIES RUN_SERIAL TRUE TIMEOUT 900)
            endif()
            if(LION_QWEN3_4B_MODEL AND LION_QWEN3_TOKENIZER_CACHE)
                add_test(NAME generation_qwen3_4b_cuda COMMAND generation_tests --4b-cuda
                    "${LION_QWEN3_4B_MODEL}" "${LION_QWEN3_TOKENIZER_CACHE}")
                set_tests_properties(generation_qwen3_4b_cuda PROPERTIES RUN_SERIAL TRUE TIMEOUT 1800)
            endif()
        endif()

        add_executable(smoke_cuda tests/test_smoke_cuda.cu)
        set_target_properties(smoke_cuda PROPERTIES
            CUDA_ARCHITECTURES 86-real
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_EXTENSIONS OFF
        )
        add_test(NAME smoke_cuda COMMAND smoke_cuda)
    endif()
endif()

if(LION_ENABLE_CUDA)
    add_subdirectory(backends/cuda/sm86)
    target_compile_definitions(lion_qwen3_forward PRIVATE LION_QWEN3_CUDA=1)
    target_link_libraries(lion_qwen3_forward PRIVATE lion_cuda_sm86)
endif()

add_library(lion_api_core STATIC
    server/json.cpp
    server/api.cpp
    server/local_api_server.cpp
)
target_include_directories(lion_api_core PUBLIC server/include)
target_compile_features(lion_api_core PUBLIC cxx_std_20)
set_target_properties(lion_api_core PROPERTIES CXX_EXTENSIONS OFF)
if(WIN32)
    target_link_libraries(lion_api_core PRIVATE ws2_32)
endif()

if(LION_BUILD_SERVER)
    if(NOT WIN32)
        message(FATAL_ERROR "LION_BUILD_SERVER requires the Windows runtime target")
    endif()
    add_executable(lion_server
        server/main.cpp
        server/runtime_service.cpp
    )
    target_link_libraries(lion_server PRIVATE lion_api_core lion_runtime)
    target_compile_features(lion_server PRIVATE cxx_std_20)
    set_target_properties(lion_server PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(lion_server PRIVATE /utf-8)
    elseif(MINGW)
        target_link_options(lion_server PRIVATE -municode)
    endif()
endif()

if(LION_BUILD_API_TESTS)
    add_executable(lion_api_tests tests/api/api_tests.cpp)
    target_link_libraries(lion_api_tests PRIVATE lion_api_core)
    target_compile_features(lion_api_tests PRIVATE cxx_std_20)
    set_target_properties(lion_api_tests PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(lion_api_tests PRIVATE /utf-8)
    endif()
    if(BUILD_TESTING)
        add_test(NAME api_local COMMAND lion_api_tests)
    endif()
endif()

if(LION_ENABLE_DESKTOP)
    add_subdirectory(apps/desktop)
endif()
