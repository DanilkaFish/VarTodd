set(VARTODD_CORE_SOURCES
    algorithms.cpp
    matrix.cpp
    nullspace.cpp
    policy_expr.cpp
    todd_generator.cpp
    todd_index.cpp
)

# Create an object library with PIC
add_library(vartodd OBJECT ${VARTODD_CORE_SOURCES})
set_target_properties(vartodd PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_link_libraries(vartodd PUBLIC unordered_dense)
if(VARTODD_ENABLE_NPY)
    find_package(Boost 1.74 REQUIRED)
    find_package(libzip REQUIRED)
    target_compile_definitions(vartodd PUBLIC VARTODD_ENABLE_NPY)
    target_link_libraries(vartodd PRIVATE cnpy++ Boost::headers libzip::zip)
endif()

target_compile_options(vartodd PRIVATE
    $<$<CONFIG:Release>:-O3 -fno-omit-frame-pointer>
    $<$<CONFIG:RelWithDebInfo>:-fno-omit-frame-pointer>
    $<$<BOOL:${VARTODD_ENABLE_NATIVE_ARCH}>:-march=native>
)

# set_property(TARGET vartodd PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
target_compile_definitions(vartodd PUBLIC
  $<$<CONFIG:Release>:NDEBUG>
  $<$<CONFIG:RelWithDebInfo>:NDEBUG>
)
# Include directories
target_include_directories(vartodd
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
