find_package(Git REQUIRED)
set(patch_file "${CMAKE_CURRENT_LIST_DIR}/manifest-index-path-compat.patch")

# FetchContent can run the patch step again against the same checkout.
execute_process(
    COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${patch_file}"
    RESULT_VARIABLE already_applied
    OUTPUT_QUIET
    ERROR_QUIET)
if(NOT already_applied STREQUAL "0")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" apply "${patch_file}"
        COMMAND_ERROR_IS_FATAL ANY)
endif()
