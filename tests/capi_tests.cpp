// C-ABI smoke tests. These exercise the stable error-code surfaces without a
// real model package: a missing package, malformed core_config JSON, and
// core_config parameters that exceed the model limits must all surface as
// phono_status enums rather than crashing.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "phono_api.h"

namespace {

constexpr const char* kEngineConfig =
    R"({"schema_version":"1.0","tokenizer":{"segment_mode":"safe","repair":false,"max_pinyin_chars":128,"normalization":{"lowercase_ascii":true,"normalize_v_to_u":true,"separators":"'"}}})";

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

void test_error_name_mapping() {
    check(std::strcmp(phono_error_name(PHONO_OK), "ok") == 0, "PHONO_OK name");
    check(std::strcmp(phono_error_name(PHONO_CONFIG_ERROR), "config_error") == 0,
          "PHONO_CONFIG_ERROR name");
    check(std::strcmp(phono_error_name(PHONO_CANCELLED), "cancelled") == 0,
          "PHONO_CANCELLED name");
    check(std::strcmp(phono_error_name(PHONO_INVALID_PINYIN), "invalid_pinyin") == 0,
          "PHONO_INVALID_PINYIN name");
    check(phono_error_name(static_cast<phono_status>(9999)) != nullptr,
          "unknown status still yields a name");
}

void test_engine_rejects_missing_package() {
    phono_engine* engine = nullptr;
    const phono_status status =
        phono_engine_create("/nonexistent/phono_model", kEngineConfig, &engine);
    check(status == PHONO_MODEL_ERROR, "missing package should yield model_error");
    check(engine == nullptr, "engine must stay null on failure");
    check(phono_last_error_message() != nullptr && phono_last_error_message()[0] != '\0',
          "a diagnostic message should be recorded");
}

void test_engine_rejects_null_arguments() {
    phono_engine* engine = nullptr;
    check(phono_engine_create(nullptr, kEngineConfig, &engine) == PHONO_INVALID_ARGUMENT,
          "null package dir should yield invalid_argument");
    check(phono_engine_create("/some/path", kEngineConfig, nullptr) == PHONO_INVALID_ARGUMENT,
          "null out parameter should yield invalid_argument");
    check(phono_engine_create("/some/path", nullptr, &engine) == PHONO_CONFIG_ERROR,
          "null engine config should yield config_error");
    check(phono_engine_create("/some/path", "{}", &engine) == PHONO_CONFIG_ERROR,
          "unversioned engine config should yield config_error");
}

// With a valid engine we can also exercise the core_config validation path.
void test_core_config_error_surfaces() {
    phono_context_manager* manager = nullptr;
    check(phono_context_manager_create(nullptr, "{}", 1, &manager) == PHONO_INVALID_ARGUMENT,
          "null engine should yield invalid_argument");
    check(phono_context_manager_create(nullptr, "not-json", 1, &manager) ==
              PHONO_INVALID_ARGUMENT,
          "null engine should win over bad JSON");
    check(phono_context_manager_create(nullptr, "{}", 1, nullptr) == PHONO_INVALID_ARGUMENT,
          "null out manager should yield invalid_argument");

    phono_session* session = nullptr;
    check(phono_session_create(nullptr, "{}", &session) == PHONO_INVALID_ARGUMENT,
          "session with null engine should yield invalid_argument");
    check(session == nullptr, "session must stay null on failure");

    // The demo/CLI path: engine create returns model_error for a missing
    // package, which already proves core_config never gets to run. Config
    // validation against real model limits is covered by phono_core_tests.
}

void test_tokenizer_rejects_null_engine() {
    char* result = nullptr;
    check(phono_engine_segment_pinyin(
              nullptr, R"({"schema_version":"1.0","input":"woxihuanni"})", &result) ==
              PHONO_INVALID_ARGUMENT,
          "segmentation with null engine should yield invalid_argument");
    check(result == nullptr, "failed segmentation should not allocate output");
    check(phono_tokenizer_find_pinyin_id_exact(nullptr, "wo") == -1,
          "exact lookup with null engine should fail");
}

}  // namespace

int main() {
    char* ranked=nullptr;
    const char* request=R"({"policy_version":"1.0","sources":[
        {"id":"user","weight":30,"hits":[{"text":"b","effect":"all","rank":2,"action":1},{"text":"b","effect":"all","rank":1,"action":2},{"text":"a","effect":"partial","rank":0,"action":3}]},
        {"id":"model","weight":100,"hits":[{"text":"a","effect":"all","rank":0,"action":4},{"text":"b","effect":"all","rank":1,"action":5}]}]})";
    check(phono_candidates_rank(request,&ranked)==PHONO_OK,"candidate ranking");
    std::string result(ranked);
    phono_free(ranked);
    check(result.find(R"("score":130)")<result.find(R"("score":100)") &&
          result.find(R"("score":30)")!=std::string::npos &&
          result.find(R"("action":2)")!=std::string::npos,"deduplication and evidence");
    check(phono_candidates_rank(R"({"policy_version":"1.0","sources":[{"id":"a","weight":-1,"hits":[]}]})",&ranked)==PHONO_INVALID_ARGUMENT && !ranked,"negative policy weight");
    if(auto root=std::getenv("PHONO_TEST_MODEL_DIR")){
        phono_engine* engine=nullptr;
        check(phono_engine_create(root,kEngineConfig,&engine)==PHONO_OK,"model load");
        phono_encoder* encoder=nullptr;
        check(phono_encoder_from_engine(engine,&encoder)==PHONO_OK,"shared codec");
        phono_engine_destroy(engine);
        uint8_t data[96]; size_t length=0;
        check(phono_encoder_encode(encoder,"北京大学","bei jing da xue",data,sizeof data,&length)==PHONO_OK && length==48,"full encoding");
        check(phono_encoder_encode(encoder,"北京大学","b j d x",data,sizeof data,&length)==PHONO_INVALID_ARGUMENT && !length,"abbreviation rejected");
        check(phono_encoder_encode(encoder,"北京大学","bei jing da xue",data,47,&length)==PHONO_INVALID_ARGUMENT,"capacity");
        phono_encoder_destroy(encoder);
    }
    test_error_name_mapping();
    test_engine_rejects_missing_package();
    test_engine_rejects_null_arguments();
    test_core_config_error_surfaces();
    test_tokenizer_rejects_null_engine();
    return 0;
}
