#include "sampling.h"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: failed: %s\n", __func__, __LINE__, #expr); \
        return false; \
    } \
} while (0)

static bool test_overrides() {
    common_params_sampling params;
    CHECK(!params.has_reasoning_sampling());

    const auto has_zero_override = [](auto field) {
        common_params_sampling single;
        single.*field = 0;
        return single.has_reasoning_sampling();
    };
    CHECK(has_zero_override(&common_params_sampling::reasoning_top_k));
    CHECK(has_zero_override(&common_params_sampling::reasoning_top_p));
    CHECK(has_zero_override(&common_params_sampling::reasoning_min_p));
    CHECK(has_zero_override(&common_params_sampling::reasoning_penalty_present));

    params.temp = 0.5f;
    params.penalty_present = 1.5f;
    params.reasoning_temp = 0.0f;
    CHECK(params.has_reasoning_sampling());
    const auto partial = params.with_reasoning_overrides();
    CHECK(partial.temp == 0.0f && params.temp == 0.5f);
    CHECK(partial.top_k == params.top_k && partial.top_p == params.top_p);
    CHECK(partial.min_p == params.min_p && partial.penalty_present == params.penalty_present);
    CHECK(!partial.has_reasoning_sampling());

    params.reasoning_top_k = 7;
    params.reasoning_top_p = 0.75f;
    params.reasoning_min_p = 0.25f;
    params.reasoning_penalty_present = 2.0f;
    const auto all = params.with_reasoning_overrides();
    CHECK(all.temp == 0.0f && all.top_k == 7 && all.top_p == 0.75f);
    CHECK(all.min_p == 0.25f && all.penalty_present == 2.0f);
    CHECK(!all.reasoning_temp && !all.reasoning_top_k && !all.reasoning_top_p);
    CHECK(!all.reasoning_min_p && !all.reasoning_penalty_present);
    return true;
}

static bool phase_is(const common_sampler_ptr & sampler, bool reasoning, float temp) {
    return common_sampler_is_reasoning(sampler.get()) == reasoning && common_sampler_get_active_temp(sampler.get()) == temp;
}

static void accept_generated(const common_sampler_ptr & sampler, const llama_tokens & tokens) {
    for (llama_token token : tokens) {
        common_sampler_accept(sampler.get(), token, true);
    }
}

static bool test_disabled(const llama_model * model, common_params_sampling params) {
    common_sampler_ptr plain(common_sampler_init(model, params));
    CHECK(!common_sampler_reasoning_budget_force(plain.get()));

    params.reasoning_control = true;
    common_sampler_ptr controlled(common_sampler_init(model, params));
    CHECK(phase_is(controlled, false, params.temp));
    CHECK(common_sampler_reasoning_budget_force(controlled.get()));

    params.reasoning_temp = 0.25f;
    params.reasoning_budget_start.clear();
    params.reasoning_budget_end.clear();
    common_sampler_ptr untagged(common_sampler_init(model, params));
    CHECK(phase_is(untagged, false, params.temp));
    CHECK(!common_sampler_reasoning_budget_force(untagged.get()));
    CHECK(common_sampler_print(untagged.get()) == common_sampler_print(plain.get()));
    return true;
}

static bool test_phases(const llama_model * model, common_params_sampling params, llama_token body) {
    params.reasoning_temp = 0.25f;
    const uint32_t requested_seed = params.seed;
    common_sampler_ptr sampler(common_sampler_init(model, params));
    CHECK(common_sampler_get_seed(sampler.get()) == requested_seed);
    CHECK(common_sampler_print(sampler.get()).find("| reasoning logits -> ") != std::string::npos);
    CHECK(phase_is(sampler, true, *params.reasoning_temp));
    common_sampler_accept(sampler.get(), body, true);
    for (llama_token token : params.reasoning_budget_end.front()) {
        CHECK(phase_is(sampler, true, *params.reasoning_temp));
        common_sampler_accept(sampler.get(), token, true);
    }
    CHECK(phase_is(sampler, false, params.temp));

    accept_generated(sampler, params.reasoning_budget_start);
    CHECK(phase_is(sampler, true, *params.reasoning_temp));
    accept_generated(sampler, params.reasoning_budget_end.front());
    CHECK(phase_is(sampler, false, params.temp));

    accept_generated(sampler, params.reasoning_budget_start);
    CHECK(common_sampler_reasoning_budget_force(sampler.get()));
    for (llama_token token : params.reasoning_budget_forced) {
        CHECK(phase_is(sampler, true, *params.reasoning_temp));
        common_sampler_accept(sampler.get(), token, true);
    }
    CHECK(phase_is(sampler, false, params.temp));

    params.generation_prompt = "<think>\n\n</think>\n\n";
    common_sampler_ptr closed(common_sampler_init(model, params));
    CHECK(phase_is(closed, false, params.temp));
    return true;
}

static float base_logit(const common_sampler_ptr & sampler, llama_token token) {
    llama_token_data candidate = { token, 0.0f, 0.0f };
    llama_token_data_array candidates = { &candidate, 1, -1, false };
    llama_sampler_apply(common_sampler_get(sampler.get()), &candidates);
    return candidate.logit;
}

static bool test_penalties(const llama_model * model, common_params_sampling params, llama_token body, llama_token prompt, bool split) {
    params.reasoning_control = true;
    if (split) {
        params.reasoning_temp = 0.25f;
    }
    common_sampler_ptr sampler(common_sampler_init(model, params));
    common_sampler_accept(sampler.get(), prompt, false);
    common_sampler_accept(sampler.get(), body, true);
    const auto & end = params.reasoning_budget_end.front();
    accept_generated(sampler, end);

    const float from_reasoning = split ? 0.0f : -params.penalty_present;
    CHECK(base_logit(sampler, body) == from_reasoning);
    CHECK(base_logit(sampler, end.back()) == from_reasoning);
    CHECK(base_logit(sampler, prompt) == -params.penalty_present);
    common_sampler_accept(sampler.get(), body, true);
    CHECK(base_logit(sampler, body) == -params.penalty_present);
    return true;
}

static bool test_invalid_reasoning_penalty(const llama_model * model, common_params_sampling params) {
    for (float penalty : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        params.reasoning_penalty_present = penalty;
        bool rejected = false;
        try {
            common_sampler_ptr sampler(common_sampler_init(model, params));
        } catch (const std::invalid_argument & e) {
            rejected = std::string(e.what()).find("reasoning_penalty_present") != std::string::npos;
        }
        CHECK(rejected);
    }
    return true;
}

static bool test_clone_copy_reset(const llama_model * model, common_params_sampling params, llama_token prompt) {
    params.reasoning_temp = 0.25f;
    common_sampler_ptr original(common_sampler_init(model, params));
    common_sampler_accept(original.get(), prompt, false);
    common_sampler_ptr clone(common_sampler_clone(original.get()));
    CHECK(phase_is(clone, true, *params.reasoning_temp));
    accept_generated(clone, params.reasoning_budget_end.front());
    CHECK(phase_is(clone, false, params.temp));
    CHECK(phase_is(original, true, *params.reasoning_temp));

    common_sampler_copy(original.get(), clone.get());
    CHECK(phase_is(clone, true, *params.reasoning_temp));
    CHECK(base_logit(clone, prompt) == -params.penalty_present);
    common_sampler_reset(clone.get());
    CHECK(phase_is(clone, true, *params.reasoning_temp));
    CHECK(base_logit(clone, prompt) == 0.0f);
    CHECK(base_logit(original, prompt) == -params.penalty_present);
    return true;
}

static bool test_sampler(const char * vocab_path) {
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_model_ptr model(llama_model_load_from_file(vocab_path, mparams));
    llama_log_set(nullptr, nullptr);
    CHECK(model);

    const auto * vocab = llama_model_get_vocab(model.get());
    const auto start  = common_tokenize(vocab, "<think>", false, true);
    const auto end    = common_tokenize(vocab, "</think>", false, true);
    const auto body   = common_tokenize(vocab, "A", false, true);
    const auto prompt = common_tokenize(vocab, "B", false, true);
    CHECK(!start.empty() && !end.empty());
    CHECK(body.size() == 1 && prompt.size() == 1 && body != prompt);

    common_params_sampling params;
    params.seed = 42;
    params.samplers = { COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TEMPERATURE };
    params.temp = 1.0f;
    params.penalty_present = 5.0f;
    params.generation_prompt = "<think>";
    params.reasoning_budget_start = start;
    params.reasoning_budget_end = { end };
    params.reasoning_budget_forced = body;
    params.reasoning_budget_forced.insert(params.reasoning_budget_forced.end(), end.begin(), end.end());

    return test_disabled(model.get(), params) && test_phases(model.get(), params, body.front()) &&
           test_invalid_reasoning_penalty(model.get(), params) &&
           test_penalties(model.get(), params, body.front(), prompt.front(), true) &&
           test_penalties(model.get(), params, body.front(), prompt.front(), false) &&
           test_clone_copy_reset(model.get(), params, prompt.front());
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <vocab-file>\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    const bool ok = test_overrides() && test_sampler(argv[1]);
    llama_backend_free();
    return ok ? 0 : 1;
}
