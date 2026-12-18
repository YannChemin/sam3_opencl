# libsam3cl: SAM 3 segmentation with OpenCL, and the sam3cl command.
# SPDX-License-Identifier: Unlicense
cmake_minimum_required(VERSION 3.16)
project(sam3cl VERSION 0.2.0 LANGUAGES C)

include(GNUInstallDirs)
set(SOVERSION 0)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(OpenCL REQUIRED)
find_package(GDAL REQUIRED)
find_package(CURL REQUIRED)
find_package(ZLIB REQUIRED)
find_package(OpenMP COMPONENTS C)
find_package(PkgConfig REQUIRED)
# GEOS >= 3.12 for the coverage simplification of the segment boundaries.
pkg_check_modules(GEOS REQUIRED IMPORTED_TARGET geos>=3.12)

add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
  COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.cl
          -DOUT=${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
  DEPENDS src/kernels.cl cmake/embed_kernels.cmake
  COMMENT "Embedding OpenCL kernels")

add_library(sam3cl SHARED
  src/api.c src/compat.c src/amg.c src/download.c src/image.c
  src/ocl_backend.c src/output.c src/polygon.c src/progress.c
  src/pth_loader.c src/sam3_model.c src/sam3_text.c src/segments.c
  src/tokenizer.c ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)
target_include_directories(sam3cl
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE src ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(sam3cl PRIVATE
  _GNU_SOURCE
  SAM3CL_DATADIR="${CMAKE_INSTALL_FULL_DATADIR}/sam3cl"
  SAM3CL_SOURCE_DATADIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
target_compile_options(sam3cl PRIVATE -O3 -Wall -Wextra
                       -Wno-unused-parameter -Wno-sign-compare)
target_link_libraries(sam3cl PRIVATE OpenCL::OpenCL GDAL::GDAL CURL::libcurl
                      ZLIB::ZLIB PkgConfig::GEOS m)
if(OpenMP_C_FOUND)
  target_link_libraries(sam3cl PRIVATE OpenMP::OpenMP_C)
endif()
set_target_properties(sam3cl PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${SOVERSION}
  C_VISIBILITY_PRESET hidden)
# Only the sam3cl_* API is exported.
target_compile_definitions(sam3cl PRIVATE SAM3CL_BUILDING)

add_executable(sam3cl-cli cli/sam3cl.c)
target_link_libraries(sam3cl-cli PRIVATE sam3cl)
target_compile_definitions(sam3cl-cli PRIVATE _GNU_SOURCE)
target_compile_options(sam3cl-cli PRIVATE -Wall -Wextra -Wno-unused-parameter)
set_target_properties(sam3cl-cli PROPERTIES OUTPUT_NAME sam3cl)

configure_file(sam3cl.pc.in sam3cl.pc @ONLY)

install(TARGETS sam3cl EXPORT sam3clTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
include(CMakePackageConfigHelpers)
set(SAM3CL_CMAKEDIR ${CMAKE_INSTALL_LIBDIR}/cmake/sam3cl)
install(EXPORT sam3clTargets NAMESPACE sam3cl:: DESTINATION ${SAM3CL_CMAKEDIR})
configure_package_config_file(cmake/sam3clConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/sam3clConfig.cmake
  INSTALL_DESTINATION ${SAM3CL_CMAKEDIR})
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/sam3clConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/sam3clConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/sam3clConfigVersion.cmake
        DESTINATION ${SAM3CL_CMAKEDIR})
install(TARGETS sam3cl-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/sam3cl.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/sam3cl.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
install(FILES data/bpe_simple_vocab_16e6.txt.gz
        DESTINATION ${CMAKE_INSTALL_DATADIR}/sam3cl)
install(FILES doc/sam3cl.1 DESTINATION ${CMAKE_INSTALL_MANDIR}/man1 OPTIONAL)
install(FILES doc/libsam3cl.3 DESTINATION ${CMAKE_INSTALL_MANDIR}/man3)
