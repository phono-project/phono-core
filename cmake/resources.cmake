# Private dependencies. No host SQLite ABI or extension loading in the SDK.
FetchContent_Declare(phono_sqlite
  URL https://www.sqlite.org/2026/sqlite-amalgamation-3540100.zip
  URL_HASH SHA256=0a9c8e34352dad46006aa82836d5383bff9dc6bc9ce5a60553c05aa30e6ad1f9)
FetchContent_Declare(phono_sha
  URL https://codeload.github.com/okdshin/PicoSHA2/tar.gz/refs/tags/v1.0.1
  URL_HASH SHA256=9983136544234e573fe07cc1a22fdf978ad7979043e7be2e9082f6d4991ff8a8
  SOURCE_SUBDIR header-only)
FetchContent_MakeAvailable(phono_sqlite phono_sha)
add_library(phono_storage STATIC ${phono_sqlite_SOURCE_DIR}/sqlite3.c)
set_target_properties(phono_storage PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
target_compile_definitions(phono_storage PRIVATE SQLITE_OMIT_LOAD_EXTENSION SQLITE_DQS=0 SQLITE_TRUSTED_SCHEMA=0)
target_include_directories(phono_storage PUBLIC ${phono_sqlite_SOURCE_DIR} ${phono_sha_SOURCE_DIR})
install(FILES ${phono_sha_SOURCE_DIR}/LICENSE DESTINATION share/licenses/picosha2 COMPONENT sdk)
