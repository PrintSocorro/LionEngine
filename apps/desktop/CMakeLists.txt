if(BUILD_TESTING AND TARGET lion_runtime)
    add_executable(lion_desktop_runtime_adapter_tests
        tests/runtime_generation_adapter_test.cpp
        src/runtime_generation_adapter.cpp
    )
    target_include_directories(lion_desktop_runtime_adapter_tests PRIVATE include)
    target_compile_features(lion_desktop_runtime_adapter_tests PRIVATE cxx_std_20)
    target_link_libraries(lion_desktop_runtime_adapter_tests PRIVATE lion_runtime)
    set_target_properties(lion_desktop_runtime_adapter_tests PROPERTIES
        CXX_EXTENSIONS OFF
    )

    if(LION_QWEN3_MODEL AND LION_QWEN3_TOKENIZER_CACHE)
        add_test(
            NAME desktop_runtime_adapter_qwen3
            COMMAND lion_desktop_runtime_adapter_tests
                "${LION_QWEN3_MODEL}"
                "${LION_QWEN3_TOKENIZER_CACHE}"
        )
        set_tests_properties(desktop_runtime_adapter_qwen3 PROPERTIES
            RUN_SERIAL TRUE
            TIMEOUT 300
        )
    endif()
endif()

find_package(Qt6 6.5 COMPONENTS Core Gui Qml Quick QuickControls2 QuickDialogs2 QUIET)

if(NOT Qt6_FOUND)
    message(STATUS "LionEngine desktop: Qt 6 QML nao encontrado; aplicativo opcional ignorado.")
    return()
endif()

qt_standard_project_setup(REQUIRES 6.5)

qt_add_library(lion_desktop_qml STATIC)

target_include_directories(lion_desktop_qml PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/lion/desktop
)

qt_add_qml_module(lion_desktop_qml
    URI LionEngine.Desktop
    VERSION 1.0
    QML_FILES
        qml/Main.qml
        qml/Theme.qml
        qml/LionButton.qml
        qml/StatusPill.qml
        qml/MetricTile.qml
        qml/MessageBubble.qml
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/include/lion/desktop/desktop_controller.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/desktop_controller.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/simulated_generation_adapter.cpp
)
target_compile_features(lion_desktop_qml PUBLIC cxx_std_20)
target_link_libraries(lion_desktop_qml
    PUBLIC
        Qt6::Core
        Qt6::Gui
        Qt6::Qml
        Qt6::Quick
        Qt6::QuickControls2
        Qt6::QuickDialogs2
)
set_target_properties(lion_desktop_qml PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_EXTENSIONS OFF
)

if(TARGET lion_runtime)
    target_sources(lion_desktop_qml
        PRIVATE
            include/lion/desktop/runtime_generation_adapter.hpp
            src/runtime_generation_adapter.cpp
    )
    target_link_libraries(lion_desktop_qml PUBLIC lion_runtime)
    target_compile_definitions(lion_desktop_qml PUBLIC LION_DESKTOP_HAS_RUNTIME=1)
endif()

qt_add_executable(lion_desktop src/main.cpp)
target_link_libraries(lion_desktop PRIVATE lion_desktop_qml lion_desktop_qmlplugin)
set_target_properties(lion_desktop PROPERTIES
    WIN32_EXECUTABLE TRUE
    MACOSX_BUNDLE TRUE
)
qt_import_qml_plugins(lion_desktop)

if(BUILD_TESTING)
    find_package(Qt6 6.5 COMPONENTS Test QUIET)
    if(Qt6Test_FOUND)
        qt_add_executable(lion_desktop_ui_tests
            tests/desktop_ui_test.cpp
        )
        target_link_libraries(lion_desktop_ui_tests
            PRIVATE
                lion_desktop_qml
                lion_desktop_qmlplugin
                Qt6::Test
                Qt6::Quick
        )
        qt_import_qml_plugins(lion_desktop_ui_tests)
        add_test(NAME desktop_ui_tests COMMAND lion_desktop_ui_tests)
        set_tests_properties(desktop_ui_tests PROPERTIES
            ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
        )
    else()
        message(STATUS "LionEngine desktop: Qt Test nao encontrado; testes de UI ignorados.")
    endif()
endif()
