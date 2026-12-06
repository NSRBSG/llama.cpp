#undef NDEBUG
#include "vram-governor.h"

#include "log.h"

#include <cassert>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <random>
#include <stdexcept>
#include <utility>

using namespace std::chrono_literals;

static constexpr size_t mib = 1u << 20;

static common_vram_info sample(uint64_t budget, uint64_t usage, uint64_t shared = 0) {
    return {budget * mib, usage * mib, shared * mib};
}

static common_vram_governor_params default_params() {
    common_vram_governor_params p;
    p.cache_max = 3072 * mib;
    return p;
}

static void stable_budget() {
    const auto p = default_params();
    common_vram_governor_state s;
    for (int t = 0; t <= 600000; t += 1000) {
        assert(common_vram_governor_step(p, s, sample(8192, 6144), p.cache_max, t) == p.cache_max);
    }
    assert(s.reserve_eff == 768 * mib && s.t_last_resize == -1);
}

static void budget_drop() {
    const auto p = default_params();
    common_vram_governor_state s;
    assert(common_vram_governor_step(p, s, sample(8192, 6144, 32), p.cache_max, 0) == p.cache_max);
    const size_t cur = common_vram_governor_step(p, s, sample(5120, 6144, 32), p.cache_max, 100);
    assert(cur == 1280 * mib);
    assert(common_vram_governor_step(p, s, sample(5120, 4352, 32), cur, 101) == cur);
}

static void non_local_usage_growth() {
    const auto p = default_params();
    common_vram_governor_state s;
    const size_t cur = p.cache_max / 2;
    assert(common_vram_governor_step(p, s, sample(8192, 4608, 32), cur, 0) == cur);
    const auto high_shared = sample(8192, 4608, 32 + 2048);
    assert(common_vram_governor_step(p, s, high_shared, cur, 1000) == cur);
    assert(common_vram_governor_step(p, s, high_shared, cur, p.grow_hold_ms) == p.cache_max);
}

static void fluctuating_budget() {
    const auto p = default_params();
    common_vram_governor_state s;
    size_t cur = common_vram_governor_step(p, s, sample(8192, 6144), p.cache_max, 0);
    int changes = 0;
    for (int t = 1000; t <= 600000; t += 1000) {
        const uint64_t budget = (t / 1000) % 2 ? 6528 - 300 : 6528 + 300;
        const size_t target = common_vram_governor_step(p, s, sample(budget, 3072 + cur / mib), cur, t);
        changes += target != cur;
        cur = target;
    }
    assert(changes == 1 && cur == 2304 * mib);
}

static void sustained_recovery() {
    const auto p = default_params();
    common_vram_governor_state s;
    assert(common_vram_governor_step(p, s, sample(8192, 6144), p.cache_max, 0) == p.cache_max);
    const size_t cur = common_vram_governor_step(p, s, sample(5120, 6144), p.cache_max, 1000);
    assert(cur == 1280 * mib);
    const auto recovered = sample(8192, 4352);
    auto early = s;
    assert(common_vram_governor_step(p, early, recovered, cur, 1001) == cur);
    assert(common_vram_governor_step(p, early, recovered, cur, 60999) == cur);
    assert(common_vram_governor_step(p, early, recovered, cur, 61000) == p.cache_max);
    assert(common_vram_governor_step(p, s, recovered, cur, 32000) == cur);
    assert(common_vram_governor_step(p, s, recovered, cur, 61000) == cur);
    assert(common_vram_governor_step(p, s, recovered, cur, 62000) == p.cache_max);
}

static void backoff_after_grow() {
    const auto p = default_params();
    common_vram_governor_state s;
    const size_t half = p.cache_max / 2;
    assert(common_vram_governor_step(p, s, sample(8192, 4608), half, 0) == half);
    assert(common_vram_governor_step(p, s, sample(8192, 4608), half, 30000) == p.cache_max);
    size_t cur = common_vram_governor_step(p, s, sample(6144, 6144), p.cache_max, 31000);
    assert(cur == 2304 * mib && s.soft_cap == cur && s.t_soft_cap == 31000);
    assert(s.grow_hold_cur == 60000);
    const auto recovered = sample(8192, 5376);
    for (int t = 32000; t < 631000; t += 1000) {
        assert(common_vram_governor_step(p, s, recovered, cur, t) == cur);
    }
    assert(common_vram_governor_step(p, s, recovered, cur, 631000) == cur);
    assert(s.t_room_since == 631000);
    assert(common_vram_governor_step(p, s, recovered, cur, 631001) == cur);
    assert(s.grow_hold_cur == p.grow_hold_ms);
    assert(common_vram_governor_step(p, s, recovered, cur, 661000) == p.cache_max);
}

static void budget_below_weights() {
    auto p = default_params();
    common_vram_governor_state s;
    assert(common_vram_governor_step(p, s, sample(8192, 6144), p.cache_max, 0) == p.cache_max);
    assert(s.u0_max == 3072 * mib);
    auto with_min = s;
    assert(common_vram_governor_step(p, s, sample(2048, 6144), p.cache_max, 1000) == 0);
    assert(common_vram_governor_step(p, s, sample(2048, 3072), 0, 2000) == 0);
    assert(s.t_last_resize == 1000);
    p.cache_min = 128 * mib;
    assert(common_vram_governor_step(p, with_min, sample(2048, 6144), p.cache_max, 1000) == p.cache_min);
}

static void repeated_shrinks() {
    auto p = default_params();
    p.cache_max = 3840 * mib;
    p.reserve = 256 * mib;
    p.min_useful = 0;
    common_vram_governor_state s;
    size_t cur = common_vram_governor_step(p, s, sample(8192, 5888), p.cache_max, 0);
    const size_t extras[] = {0, 256 * mib, 768 * mib, 1792 * mib};
    int64_t t = 0;
    for (size_t extra : extras) {
        t += 1000;
        const uint64_t usage = 2048 + cur / mib;
        const size_t target = common_vram_governor_step(p, s, sample(usage, usage), cur, t);
        assert(cur - target == p.step + extra);
        cur = target;
    }
    assert(s.n_recent_shrinks == 4);
    s.n_recent_shrinks = 99;
    assert(common_vram_governor_step(p, s, sample(5888, 5888), p.cache_max, t + 1000) == p.cache_max - 2048 * mib);
    assert(s.n_recent_shrinks == 100);
    s.n_recent_shrinks = INT_MAX;
    assert(common_vram_governor_step(p, s, sample(5888, 5888), p.cache_max, t + 2000) == p.cache_max - 2048 * mib);
}

static void process_usage_growth() {
    const auto p = default_params();
    common_vram_governor_state s;
    assert(common_vram_governor_step(p, s, sample(8192, 6144), p.cache_max, 0) == p.cache_max);
    assert(s.reserve_eff == 768 * mib);
    assert(common_vram_governor_step(p, s, sample(8192, 7944), p.cache_max, 599999) == p.cache_max);
    assert(s.reserve_eff == 186 * mib && s.u0_max == 4872ull * mib);
    assert(common_vram_governor_step(p, s, sample(8192, 8192), p.cache_max, 600000) == p.cache_max - p.step);
}

static void quantized_cache_size() {
    auto p = default_params();
    if (SIZE_MAX >= 4992ull * mib) {
        p.cache_max = size_t(4992ull * mib);
    }
    common_vram_governor_state s;
    const size_t cur = p.cache_max - 4 * mib;
    for (int t = 0; t <= 120000; t += 1000) {
        assert(common_vram_governor_step(p, s, sample(12288, 8192), cur, t) == cur);
    }
    assert(s.t_last_grow < 0);
    s = {};
    p.cache_max = 128 * mib;
    assert(common_vram_governor_step(p, s, sample(2048, 1024), 0, 0) == 0);
    assert(common_vram_governor_step(p, s, sample(2048, 1024), 0, 30000) == p.cache_max);
}

static void small_reserve_and_early_time() {
    auto p = default_params();
    p.reserve = 32 * mib;
    common_vram_governor_state s;
    assert(common_vram_governor_step(p, s, sample(3071, 3072), p.cache_max, 12) == 2816 * mib);
    assert(s.u0_max == 0 && s.reserve_eff == p.reserve && s.t_last_resize == 12);
    assert(common_vram_governor_step(p, s, sample(0, 3072), 2816 * mib, 13) == 2816 * mib);
    assert(common_vram_governor_step(p, s, {0, UINT64_MAX, UINT64_MAX}, 2816 * mib, 1012) == 0);
    s = {};
    p.reserve = SIZE_MAX;
    assert(common_vram_governor_step(p, s, {UINT64_MAX, 0, 0}, p.cache_max, 1) == p.cache_max);
    p.step = SIZE_MAX;
    assert(common_vram_governor_step(p, s, {0, UINT64_MAX, 0}, p.cache_max, 2) == 0);
}

struct file_observations {
    std::promise<int> first_wait;
    std::atomic<int> queries{0};
};

struct observed_file_wait : common_vram_probe {
    observed_file_wait(const std::string & spec, file_observations & seen)
        : file(common_vram_probe_init(spec, "", 0)), seen(seen) {}

    bool query(common_vram_info & info) override {
        ++seen.queries;
        return file->query(info);
    }
    bool wait_change(int timeout_ms) override {
        std::call_once(once, [this, timeout_ms] { seen.first_wait.set_value(timeout_ms); });
        return file->wait_change(timeout_ms);
    }
    void cancel_wait() override { file->cancel_wait(); }
    int64_t manual_target() override { return file->manual_target(); }
    std::string describe() const override { return file->describe(); }

    std::unique_ptr<common_vram_probe> file;
    file_observations & seen;
    std::once_flag once;
};

// Throw so that a failed check releases the governor, files and environment overrides.
#define CHECK(expr) do { if (!(expr)) { throw std::runtime_error(#expr); } } while (false)

struct temp_sample {
    std::filesystem::path dir;
    std::filesystem::path path;

    temp_sample() {
        const auto temp = std::filesystem::temp_directory_path();
        std::random_device random;
        do {
            dir = temp / ("test-vram-governor-" + std::to_string(random()));
            path = dir / "sample.txt";
        } while (!std::filesystem::create_directory(dir));
    }

    ~temp_sample() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        std::filesystem::remove(dir, ec);
    }

    std::string spec() const {
        const auto utf8 = path.u8string();
        return "file:" + std::string(utf8.begin(), utf8.end());
    }

    void write(const std::string & contents) const {
        std::ofstream out(path, std::ios::binary);
        out << contents;
        out.close();
        CHECK(out);
    }
};

static void monitor_file() {
    temp_sample input;
    const auto spec = input.spec();
    auto probe = common_vram_probe_init(spec, "", 0);
    common_vram_info info;
    CHECK(probe && !probe->query(info) && probe->describe() == "probe " + spec);
    auto write_sample = [&](const char * line) {
        input.write(std::string("# MiB\n budget_mib = 8192 # local\nusage_mib=6144\nshared_mib=32\n") + line + "\n");
    };
    write_sample("target_mib=512");
    CHECK(probe->query(info) && probe->manual_target() == 512 * mib);
    CHECK(info.budget == 8192ull * mib && info.usage == 6144ull * mib && info.usage_shared == 32 * mib);
    write_sample("");
    CHECK(probe->query(info) && probe->manual_target() == -1);
    write_sample("target_mib=768");

    std::mutex mutex;
    std::condition_variable cv;
    unsigned calls = 0;
    size_t last = 0;
    auto callback = [&](size_t target) {
        std::lock_guard<std::mutex> lock(mutex);
        ++calls;
        last = target;
        cv.notify_one();
    };
    auto p = default_params();
    p.poll_ms = 50;
    {
        common_vram_governor governor(p, std::move(probe), p.cache_max, callback);
        std::unique_lock<std::mutex> lock(mutex);
        CHECK(cv.wait_for(lock, 5s, [&] { return calls != 0; }));
        CHECK(calls == 1 && last == 768 * mib);
        CHECK(!cv.wait_for(lock, 200ms, [&] { return calls > 1; }));
        governor.pause(true);
        write_sample("target_mib=1024");
        governor.notify_resized(last);
        CHECK(!cv.wait_for(lock, 250ms, [&] { return calls > 1; }));
        governor.pause(false);
        CHECK(cv.wait_for(lock, 5s, [&] { return calls > 1; }));
        CHECK(calls == 2 && last == 1024 * mib);
        governor.notify_resized(last);
        CHECK(!cv.wait_for(lock, 200ms, [&] { return calls > 2; }));
    }

    file_observations seen;
    auto observed = std::make_unique<observed_file_wait>(spec, seen);
    auto waiting = seen.first_wait.get_future();
    p.poll_ms = 10000;
    auto governor = std::make_unique<common_vram_governor>(p, std::move(observed), p.cache_max, callback);
    CHECK(waiting.wait_for(5s) == std::future_status::ready);
    const auto start = std::chrono::steady_clock::now();
    governor.reset();
    CHECK(std::chrono::steady_clock::now() - start < 1s && calls == 2);
}

static void incomplete_file() {
    temp_sample input;
    auto probe = common_vram_probe_init(input.spec(), "", 0);
    common_vram_info info;
    input.write("\xef\xbb\xbf" "budget_mib=8192\r\nusage_mib=123\r\n");
    CHECK(probe->query(info) && info.budget == 8192ull * mib && info.usage == 123 * mib);
    input.write("\xef\xbb\xbf" "target_mib=0\n");
    CHECK(probe->query(info) && probe->manual_target() == 0);
    for (const char * invalid : {"", "# comment\n", "budget_mi", "usage_mib=20\nshared_mib=0\n", "budget_mib=\n", "unknown=12\n"}) {
        input.write(invalid);
        CHECK(!probe->query(info) && probe->manual_target() == -1);
    }
}

struct interrupted_file_probe : observed_file_wait {
    interrupted_file_probe(const std::string & spec, file_observations & seen)
        : observed_file_wait(spec, seen), missing(common_vram_probe_init(spec + "-missing", "", 0)) {}

    bool query(common_vram_info & info) override {
        const int n = ++seen.queries;
        return (n == 3 || n == 4 || n == 6) ? missing->query(info) : file->query(info);
    }
    std::unique_ptr<common_vram_probe> missing;
};

static void interrupted_recovery() {
    temp_sample input;
    input.write("budget_mib=8192\nusage_mib=1024\n");
    file_observations seen;
    auto probe = std::make_unique<interrupted_file_probe>(input.spec(), seen);
    auto p = default_params();
    p.poll_ms = 50;
    p.grow_hold_ms = 20;
    std::promise<int> first_grow;
    std::once_flag posted;
    auto read_number = first_grow.get_future();
    common_vram_governor governor(p, std::move(probe), 0, [&](size_t target) {
        std::call_once(posted, [&] { first_grow.set_value(target == p.cache_max ? seen.queries.load() : -1); });
    });
    CHECK(read_number.wait_for(5s) == std::future_status::ready);
    // Read 7 is the first good sample after the second outage. Only read 8 can grow.
    CHECK(read_number.get() == 8);
}

static void monitor_arguments() {
    temp_sample input;
    input.write("budget_mib=8192\n");
    auto p = default_params();
    {
        file_observations seen;
        auto probe = std::make_unique<observed_file_wait>(input.spec(), seen);
        auto waiting = seen.first_wait.get_future();
        common_vram_governor governor(p, std::move(probe), p.cache_max, {});
        CHECK(waiting.wait_for(100ms) == std::future_status::timeout);
        CHECK(seen.queries.load() == 0);
    }
    for (int poll_ms : {0, -1}) {
        file_observations seen;
        auto probe = std::make_unique<observed_file_wait>(input.spec(), seen);
        auto waiting = seen.first_wait.get_future();
        p.poll_ms = poll_ms;
        common_vram_governor governor(p, std::move(probe), p.cache_max, [](size_t) {});
        CHECK(waiting.wait_for(5s) == std::future_status::ready && waiting.get() == 1);
    }
}

static common_vram_info physical_sample(uint64_t budget, uint64_t usage, uint64_t total, uint64_t used, uint64_t resident) {
    return {budget * mib, usage * mib, 0, total * mib, used * mib, resident * mib};
}

static void idle_eviction() {
    if (SIZE_MAX < 4992ull * mib) {
        return;
    }
    auto p = default_params();
    p.cache_max = size_t(4992ull * mib);
    const size_t cur = size_t(4352ull * mib);
    common_vram_governor_state s;
    auto info = physical_sample(11226, 9688, 11994, 11775, 6631);
    for (int t = 0; t <= 600000; t += 1000) {
        CHECK(common_vram_governor_step(p, s, info, cur, t) == cur);
        CHECK(s.t_room_since == -1 && s.growth_blocked_by_phys);
    }
    auto budget_only = info;
    budget_only.phys_total = 0;
    common_vram_governor_state control;
    CHECK(common_vram_governor_step(p, control, budget_only, cur, 0) == cur);
    CHECK(common_vram_governor_step(p, control, budget_only, cur, p.grow_hold_ms) == p.cache_max);

    info.phys_used = 7481ull * mib;
    CHECK(common_vram_governor_step(p, s, info, cur, 601000) == cur);
    CHECK(s.t_room_since == 601000 && !s.growth_blocked_by_phys);
    CHECK(common_vram_governor_step(p, s, info, cur, 601000 + p.grow_hold_ms - 1) == cur);
    // After the 768 MiB reserve, 688 MiB is enough for two 256 MiB steps.
    CHECK(common_vram_governor_step(p, s, info, cur, 601000 + p.grow_hold_ms) == cur + 512 * mib);
}

static void unreadable_resets_hold() {
    const auto p = default_params();
    const size_t cur = p.cache_max / 2;
    const auto good = physical_sample(8192, 4096, 8192, 4096, 4096);
    for (auto field : {&common_vram_info::phys_used, &common_vram_info::phys_resident}) {
        common_vram_governor_state s;
        auto missing = good;
        missing.*field = UINT64_MAX;
        CHECK(common_vram_governor_step(p, s, good, cur, 0) == cur);
        CHECK(common_vram_governor_step(p, s, missing, cur, 60000) == cur && s.t_room_since == -1);
        CHECK(common_vram_governor_step(p, s, good, cur, 61000) == cur && s.t_room_since == 61000);
        CHECK(common_vram_governor_step(p, s, good, cur, 61000 + p.grow_hold_ms - 1) == cur);
        CHECK(common_vram_governor_step(p, s, good, cur, 61000 + p.grow_hold_ms) == p.cache_max);
    }
}

static void physical_usage_does_not_shrink() {
    const auto p = default_params();
    auto info = physical_sample(8192, 6144, 12288, 12288, 4096);
    common_vram_governor_state s;
    CHECK(common_vram_governor_step(p, s, info, p.cache_max, 0) == p.cache_max);
    CHECK(!s.growth_blocked_by_phys);
    info.budget = 5120ull * mib;
    info.phys_used = info.phys_resident = info.usage;
    auto control = s;
    const size_t shrunk = common_vram_governor_step(p, s, info, p.cache_max, 1000);
    CHECK(shrunk == 1280 * mib);
    info.phys_total = 0;
    CHECK(common_vram_governor_step(p, control, info, p.cache_max, 1000) == shrunk);
}

static void physical_headroom_bounds() {
    auto p = default_params();
    p.grow_hold_ms = 0;
    const size_t cur = 1024 * mib;
    auto target = [&](common_vram_info info) {
        common_vram_governor_state s;
        return common_vram_governor_step(p, s, info, cur, 0);
    };
    CHECK(target(physical_sample(8192, 4096, 8192, 6657, 4100)) == cur + 512 * mib);
    CHECK(target(physical_sample(8192, 4096, 8192, 8193, 4096)) == cur);
    const uint64_t usage = UINT64_MAX - 2048ull * mib;
    CHECK(target({UINT64_MAX, usage, 0, 1, UINT64_MAX - 1, 0}) == cur);
    CHECK(target({UINT64_MAX, usage, 0, UINT64_MAX, 1, 0}) == cur + 1024 * mib);
}

struct unreadable_file_probe : observed_file_wait {
    using observed_file_wait::observed_file_wait;
    bool query(common_vram_info & info) override {
        if (!observed_file_wait::query(info)) {
            return false;
        }
        info.phys_total = 8192ull * mib;
        info.phys_used = info.usage;
        if (seen.queries.load() >= 6) {
            info.phys_resident = info.usage;
        }
        return true;
    }
};

static void monitor_unreadable_residency() {
    temp_sample input;
    input.write("budget_mib=8192\nusage_mib=1024\n");
    file_observations seen;
    auto probe = std::make_unique<unreadable_file_probe>(input.spec(), seen);
    auto p = default_params();
    p.poll_ms = 20;
    p.grow_hold_ms = 0;
    std::promise<int> first_grow;
    auto read_number = first_grow.get_future();
    common_vram_governor governor(p, std::move(probe), 0, [&](size_t target) {
        first_grow.set_value(target == p.cache_max ? seen.queries.load() : -1);
    });
    CHECK(read_number.wait_for(5s) == std::future_status::ready && read_number.get() == 6);
}

struct saved_env {
    const char * name;
    bool existed;
    std::string old_value;

    explicit saved_env(const char * name) : name(name) {
        const char * value = std::getenv(name);
        existed = value != nullptr;
        if (existed) {
            old_value = value;
        }
    }

    int set(const char * value) const {
#ifdef _WIN32
        return _putenv_s(name, value ? value : "");
#else
        return value ? setenv(name, value, 1) : unsetenv(name);
#endif
    }

    ~saved_env() { set(existed ? old_value.c_str() : nullptr); }
};

static void environment_overrides() {
    saved_env source("LLAMA_MOE_CACHE_ELASTIC_PROBE");
    saved_env step("LLAMA_MOE_CACHE_ELASTIC_STEP_MIB");
    saved_env minimum("LLAMA_MOE_CACHE_ELASTIC_MIN_USEFUL_MIB");
    saved_env hold("LLAMA_MOE_CACHE_ELASTIC_GROW_HOLD_S");
    saved_env poll("LLAMA_MOE_CACHE_ELASTIC_POLL_MS");
    CHECK(source.set("file:sample") == 0 && step.set("16") == 0 && minimum.set("0") == 0);
    CHECK(hold.set("1") == 0 && poll.set("50") == 0);
    auto p = default_params();
    std::string spec;
    common_vram_governor_apply_env(p, spec);
    CHECK(spec == "file:sample" && p.step == 16 * mib && p.min_useful == 0 && p.grow_hold_ms == 1000 && p.poll_ms == 50);
    CHECK(step.set("18446744073709551615") == 0);
    common_vram_governor_apply_env(p, spec);
    CHECK(p.step == 16 * mib);
}

int main() {
    common_log_set_verbosity_thold(LOG_LEVEL_WARN);
    stable_budget();
    budget_drop();
    non_local_usage_growth();
    fluctuating_budget();
    sustained_recovery();
    backoff_after_grow();
    budget_below_weights();
    repeated_shrinks();
    process_usage_growth();
    quantized_cache_size();
    small_reserve_and_early_time();
    int passed = 11;
    for (auto test : {monitor_file, incomplete_file, interrupted_recovery, monitor_arguments, environment_overrides,
                      idle_eviction, unreadable_resets_hold, physical_usage_does_not_shrink, physical_headroom_bounds, monitor_unreadable_residency}) {
        try {
            test();
            ++passed;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "test-vram-governor: check failed: %s\n", e.what());
        }
    }
    common_log_flush(common_log_main());
    std::printf("test-vram-governor: %d cases passed\n", passed);
    return passed == 21 ? 0 : 1;
}
