if(POLICY CMP0078)
    cmake_policy(SET CMP0078 NEW)
endif()

if (${CMAKE_VERSION} VERSION_GREATER_EQUAL "3.13")
    project(_${EZC3D_NAME})
else()
    project(${EZC3D_NAME})
endif()

# Set up swig
if(DEFINED SWIG_EXECUTABLE AND NOT EXISTS "${SWIG_EXECUTABLE}")
    unset(SWIG_EXECUTABLE CACHE)
endif()
if(DEFINED SWIG_DIR AND NOT EXISTS "${SWIG_DIR}")
    unset(SWIG_DIR CACHE)
endif()
find_package(SWIG REQUIRED)
include(${SWIG_USE_FILE})

# include python
set(Python3_FIND_VIRTUALENV FIRST)
set(Python3_FIND_STRATEGY LOCATION)
if(DEFINED ENV{CONDA_PREFIX} AND NOT DEFINED Python3_ROOT_DIR)
    set(Python3_ROOT_DIR "$ENV{CONDA_PREFIX}")
endif()
if(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/bin/python" AND NOT DEFINED Python3_EXECUTABLE)
    set(Python3_EXECUTABLE "$ENV{CONDA_PREFIX}/bin/python")
endif()

# Detect whether the selected interpreter is a free-threaded (no-GIL) build.
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(1 if sysconfig.get_config_var('Py_GIL_DISABLED') else 0)"
    OUTPUT_VARIABLE PYTHON3_GIL_DISABLED
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

if(SKBUILD)
    # Newer CMake versions handle NumPy through FindPython3.
    # Keep a fallback to legacy FindNumPy for older toolchains.
    find_package(Python3 QUIET COMPONENTS Interpreter Development.Module NumPy)
    if(Python3_Interpreter_FOUND AND Python3_Development.Module_FOUND AND Python3_NumPy_FOUND)
        include_directories(${Python3_INCLUDE_DIRS})
        include_directories(${Python3_NumPy_INCLUDE_DIRS})
    else()
        find_package(NumPy REQUIRED)
        include_directories(${PYTHON_INCLUDE_DIR})
        include_directories(${NumPy_INCLUDE_DIRS})
    endif()
else()
    # On some recent CMake + Python toolchains (notably free-threaded builds),
    # Development may be reported missing even when NumPy is available.
    find_package(Python3 REQUIRED
        COMPONENTS Interpreter Development.Module NumPy
    )
    find_package(Python3 QUIET COMPONENTS Development.Module)

    if(Python3_Development.Module_FOUND)
        include_directories(${Python3_INCLUDE_DIRS})
    else()
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_path('include'))"
            OUTPUT_VARIABLE PYTHON3_INCLUDE_DIR_FROM_INTERPRETER
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(PYTHON3_INCLUDE_DIR_FROM_INTERPRETER)
            include_directories(${PYTHON3_INCLUDE_DIR_FROM_INTERPRETER})
        else()
            message(FATAL_ERROR "Could not determine Python include directory. Install Python development headers or use a Python environment with dev files.")
        endif()
    endif()

    include_directories(${Python3_NumPy_INCLUDE_DIRS})
endif()

if(WIN32)
    if(SKBUILD)
        get_filename_component(PYTHON_LIB_DIR ${PYTHON_LIBRARY} DIRECTORY)
        link_directories(${PYTHON_LIB_DIR})
    else()
        link_directories(${Python3_RUNTIME_LIBRARY_DIRS}/libs)
    endif()
endif()

# Add swig module
set(CMAKE_SWIG_FLAGS "")
set(I_SOURCE_FILE "${EZC3D_NAME}_python.i")

set_property(SOURCE "${I_SOURCE_FILE}"
    PROPERTY CPLUSPLUS ON
)
SWIG_ADD_LIBRARY(${PROJECT_NAME}
    TYPE MODULE
    LANGUAGE "python"
    SOURCES "${I_SOURCE_FILE}"
)
if(TARGET ${PROJECT_NAME})
    set(PYTHON_PROJECT_NAME ${PROJECT_NAME})
elseif(TARGET _${PROJECT_NAME})
    set(PYTHON_PROJECT_NAME _${PROJECT_NAME})
else()
    message(FATAL_ERROR "Could not find generated SWIG target for ${PROJECT_NAME}")
endif()
set(PYTHON3_EXTENSION_LINK_TARGET "")
if(TARGET Python3::Module)
    set(PYTHON3_EXTENSION_LINK_TARGET Python3::Module)
elseif(TARGET Python3::Python)
    set(PYTHON3_EXTENSION_LINK_TARGET Python3::Python)
elseif(Python3_LIBRARY)
    set(PYTHON3_EXTENSION_LINK_TARGET "${Python3_LIBRARY}")
elseif(Python3_LIBRARIES)
    set(PYTHON3_EXTENSION_LINK_TARGET "${Python3_LIBRARIES}")
endif()

target_link_libraries(${PYTHON_PROJECT_NAME} PRIVATE
    "${EZC3D_NAME}"
)
if(PYTHON3_EXTENSION_LINK_TARGET)
    target_link_libraries(${PYTHON_PROJECT_NAME} PRIVATE ${PYTHON3_EXTENSION_LINK_TARGET})
endif()

if(PYTHON3_GIL_DISABLED STREQUAL "1")
    target_compile_definitions(${PYTHON_PROJECT_NAME} PRIVATE SWIGPYTHON_NOGIL)
endif()

# Add headers
set_target_properties(${PYTHON_PROJECT_NAME} PROPERTIES
    SWIG_INCLUDE_DIRECTORIES
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include;${CMAKE_CURRENT_SOURCE_DIR}/../../include/ezc3d;${EZC3D_BINARY_DIR}/include;${EZC3D_BINARY_DIR}/include/ezc3d"
)

if(APPLE)
    set_target_properties(${PYTHON_PROJECT_NAME} PROPERTIES
        SUFFIX ".so")
    set_property(TARGET ${PYTHON_PROJECT_NAME} APPEND PROPERTY
        LINK_FLAGS "-flat_namespace -undefined suppress")
endif()
set_target_properties(${PYTHON_PROJECT_NAME} PROPERTIES
    PREFIX ""
)

# Define the python install 
if(SKBUILD)
    set(PYTHON_INSTALL_PREFIX "ezc3d" CACHE PATH
    "Path where to install the python binder, default is $Python_LIB/site-package/ezc3d"
    )
else()
    set(PYTHON_INSTALL_PREFIX "${Python3_SITELIB}/${EZC3D_NAME}" CACHE PATH
        "Path where to install the python binder, default is $Python_LIB/site-package/ezc3d"
    )
endif()

# Install to the proper directories
INSTALL(FILES "${CMAKE_CURRENT_BINARY_DIR}/${EZC3D_NAME}.py"
    DESTINATION "${PYTHON_INSTALL_PREFIX}"
)

INSTALL(FILES "${CMAKE_CURRENT_SOURCE_DIR}/__init__.py"
    DESTINATION "${PYTHON_INSTALL_PREFIX}"
)


# Create the version file
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/_version.py.in"
    "${CMAKE_CURRENT_BINARY_DIR}/_version.py"
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_version.py"
    DESTINATION "${PYTHON_INSTALL_PREFIX}"
)

# Check if swig has its version 3 or 4, to choose the right place to put the library
if(${SWIG_VERSION} MATCHES "^3(\.[0-9]*)*$")
    if ("${PYTHON_INSTALL_PREFIX}" STREQUAL "${Python3_SITELIB}/${EZC3D_NAME}")
        set(PYTHON_PROJECT_INSTALL_DESTINATION "${Python3_SITELIB}")
    else()
        set(PYTHON_PROJECT_INSTALL_DESTINATION "${PYTHON_INSTALL_PREFIX}")
    endif()
elseif(${SWIG_VERSION} MATCHES "^4(\.[0-9]*)*$")
    set(PYTHON_PROJECT_INSTALL_DESTINATION "${PYTHON_INSTALL_PREFIX}")
else()
    message( FATAL_ERROR "Swig must be version 3 or 4" )
endif()
# Set the RPATH of the extension so it can find the ezc3d library once installed
if(SKBUILD)
    # In a wheel, CMAKE_INSTALL_PREFIX is only a temporary staging directory, so
    # the RPATH must be relative to the extension module. With the defaults of
    # pyproject.toml (CMAKE_INSTALL_LIBDIR=ezc3d), the library sits next to it.
    get_filename_component(EZC3D_PYTHON_MODULE_DIR "${PYTHON_PROJECT_INSTALL_DESTINATION}"
        ABSOLUTE BASE_DIR "${CMAKE_INSTALL_PREFIX}")
    get_filename_component(EZC3D_PYTHON_LIB_DIR "${CMAKE_INSTALL_LIBDIR}"
        ABSOLUTE BASE_DIR "${CMAKE_INSTALL_PREFIX}")
    file(RELATIVE_PATH EZC3D_PYTHON_LIB_RELATIVE_DIR
        "${EZC3D_PYTHON_MODULE_DIR}" "${EZC3D_PYTHON_LIB_DIR}")
    if(APPLE)
        set(EZC3D_PYTHON_INSTALL_RPATH "@loader_path")
    else()
        set(EZC3D_PYTHON_INSTALL_RPATH "$ORIGIN")
    endif()
    if(EZC3D_PYTHON_LIB_RELATIVE_DIR)
        string(APPEND EZC3D_PYTHON_INSTALL_RPATH "/${EZC3D_PYTHON_LIB_RELATIVE_DIR}")
    endif()
    # Do not leak build-machine paths into the wheel
    set_target_properties(${PYTHON_PROJECT_NAME} PROPERTIES
        INSTALL_RPATH "${EZC3D_PYTHON_INSTALL_RPATH}"
        INSTALL_RPATH_USE_LINK_PATH FALSE
    )
else()
    set_target_properties(${PYTHON_PROJECT_NAME} PROPERTIES
        INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}"
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
endif()

# Install the library
INSTALL(TARGETS ${PYTHON_PROJECT_NAME}
    DESTINATION "${PYTHON_PROJECT_INSTALL_DESTINATION}"
)
