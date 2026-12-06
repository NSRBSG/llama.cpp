#include "vram-governor.h"

#include "log.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string_view>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>
#endif

static constexpr size_t mib = 1u << 20;

template<typename T>
static bool parse_integer(std::string_view text, T & value) {
    if (text.empty()) {
        return false;
    }
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc() && result.ptr == end;
}

template<typename T>
static void apply_number(const char * name, T & field, uint64_t minimum, uint64_t unit) {
    if (const char * text = std::getenv(name)) {
        uint64_t value;
        if (parse_integer(text, value) && value >= minimum && value <= std::numeric_limits<T>::max() / unit) {
            field = static_cast<T>(value * unit);
        } else {
            LOG_WRN("vram: invalid %s, ignoring override\n", name);
        }
    }
}

void common_vram_governor_apply_env(common_vram_governor_params & p, std::string & probe_spec) {
#ifdef _WIN32
    if (probe_spec.empty()) {
        probe_spec = "dxgi";
    }
#endif
    const char * spec = std::getenv("LLAMA_MOE_CACHE_ELASTIC_PROBE");
    if (spec && *spec) {
        probe_spec = spec;
    }
    apply_number("LLAMA_MOE_CACHE_ELASTIC_STEP_MIB",       p.step,         16, mib);
    apply_number("LLAMA_MOE_CACHE_ELASTIC_MIN_USEFUL_MIB", p.min_useful,    0, mib);
    apply_number("LLAMA_MOE_CACHE_ELASTIC_GROW_HOLD_S",    p.grow_hold_ms,  1, 1000);
    apply_number("LLAMA_MOE_CACHE_ELASTIC_POLL_MS",        p.poll_ms,      50, 1);
}

static std::string_view trim(std::string_view text) {
    const char * spaces = " \t\r\n\f\v";
    const auto first = text.find_first_not_of(spaces);
    if (first == text.npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(spaces) - first + 1);
}

struct file_vram_probe : common_vram_probe {
    explicit file_vram_probe(std::string path) : path(std::move(path)) {}

    bool query(common_vram_info & info) override {
        std::ifstream file(std::filesystem::u8path(path));
        common_vram_info sample;
        int64_t target = -1;
        manual = -1;
        bool first_line = true;
        bool has_budget_or_target = false;
        std::string line;
        while (std::getline(file, line)) {
            if (first_line) {
                first_line = false;
                if (line.compare(0, 3, "\xef\xbb\xbf") == 0) {
                    line.erase(0, 3);
                }
            }
            const auto entry = std::string_view(line).substr(0, line.find('#'));
            const auto equals = entry.find('=');
            if (equals == entry.npos) {
                continue;
            }
            const auto key = trim(entry.substr(0, equals));
            const auto value = trim(entry.substr(equals + 1));
            if (key == "target_mib") {
                int64_t n;
                if (!parse_integer(value, n) || n > INT64_MAX / int64_t(mib)) {
                    return false;
                }
                target = n < 0 ? -1 : n * int64_t(mib);
                has_budget_or_target = true;
            } else if (key == "budget_mib" || key == "usage_mib" || key == "shared_mib") {
                uint64_t n;
                if (!parse_integer(value, n) || n > UINT64_MAX / mib) {
                    return false;
                }
                if (key == "budget_mib") {
                    sample.budget = n * mib;
                    has_budget_or_target = true;
                } else if (key == "usage_mib") {
                    sample.usage = n * mib;
                } else {
                    sample.usage_shared = n * mib;
                }
            }
        }
        if (!has_budget_or_target || !file.eof() || file.bad()) {
            return false;
        }
        info = sample;
        manual = target;
        return true;
    }

    bool wait_change(int timeout_ms) override {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] { return cancelled; });
        return false;
    }

    void cancel_wait() override {
        std::lock_guard<std::mutex> lock(mutex);
        cancelled = true;
        cv.notify_all();
    }

    int64_t manual_target() override { return manual; }
    std::string describe() const override { return "probe file:" + path; }

private:
    std::string path;
    int64_t manual = -1;
    std::condition_variable cv;
    std::mutex mutex;
    bool cancelled = false;
};

#ifdef _WIN32
struct pdh_memory_counter {
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER counter = nullptr;

    void open(const wchar_t * path) {
        PDH_HQUERY q;
        if (PdhOpenQueryW(nullptr, 0, &q) == ERROR_SUCCESS) {
            if (PdhAddEnglishCounterW(q, path, 0, &counter) == ERROR_SUCCESS) {
                query = q;
            } else {
                PdhCloseQuery(q);
            }
        }
    }

    ~pdh_memory_counter() {
        if (query) { PdhCloseQuery(query); }
    }

    uint64_t read() const {
        PDH_FMT_COUNTERVALUE value;
        if (!query || PdhCollectQueryData(query) != ERROR_SUCCESS ||
            PdhGetFormattedCounterValue(counter, PDH_FMT_LARGE, nullptr, &value) != ERROR_SUCCESS ||
            (value.CStatus != PDH_CSTATUS_VALID_DATA && value.CStatus != PDH_CSTATUS_NEW_DATA) || value.largeValue < 0) {
            return UINT64_MAX;
        }
        return uint64_t(value.largeValue);
    }
};

struct dxgi_vram_probe : common_vram_probe {
    static constexpr DWORD event_coalesce_ms = 100;
    IDXGIAdapter3 * adapter = nullptr;
    HANDLE stop_event = nullptr;
    HANDLE budget_event = nullptr;
    DWORD cookie = 0;
    uint64_t dedicated = 0;
    pdh_memory_counter adapter_usage;
    pdh_memory_counter process_usage;
    std::string description;

    ~dxgi_vram_probe() override {
        if (cookie)       { adapter->UnregisterVideoMemoryBudgetChangeNotification(cookie); }
        if (budget_event) { CloseHandle(budget_event); }
        if (stop_event)   { CloseHandle(stop_event); }
        if (adapter)      { adapter->Release(); }
    }

    bool query(common_vram_info & info) override {
        DXGI_QUERY_VIDEO_MEMORY_INFO local, shared;
        if (FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
            FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared))) {
            return false;
        }
        info = {local.Budget, local.CurrentUsage, shared.CurrentUsage};
        if (dedicated && local.Budget <= dedicated) {
            info.phys_total = dedicated;
            info.phys_used = adapter_usage.read();
            info.phys_resident = process_usage.read();
        }
        return true;
    }

    bool wait_change(int timeout_ms) override {
        if (budget_event) {
            HANDLE events[] = { stop_event, budget_event };
            if (WaitForMultipleObjects(2, events, FALSE, timeout_ms) != WAIT_OBJECT_0 + 1) {
                return false;
            }
            return WaitForSingleObject(stop_event, event_coalesce_ms) == WAIT_TIMEOUT;
        }
        WaitForSingleObject(stop_event, timeout_ms);
        return false;
    }

    void cancel_wait() override { SetEvent(stop_event); }
    std::string describe() const override { return description; }
};

struct dxgi_release {
    void operator()(IUnknown * object) const { object->Release(); }
};

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wlanguage-extension-token" // IID_PPV_ARGS uses __uuidof.
#endif
static std::unique_ptr<common_vram_probe> make_dxgi_probe(const std::string & device_desc, uint64_t device_total) {
    const char * index = std::getenv("LLAMA_MOE_CACHE_ELASTIC_ADAPTER");
    UINT requested = 0;
    if (index && !parse_integer(index, requested)) {
        LOG_WRN("vram: invalid LLAMA_MOE_CACHE_ELASTIC_ADAPTER, disabling DXGI probe\n");
        return nullptr;
    }
    IDXGIFactory1 * factory_raw = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory_raw)))) {
        return nullptr;
    }
    std::unique_ptr<IDXGIFactory1, dxgi_release> factory(factory_raw);
    std::unique_ptr<IDXGIAdapter1, dxgi_release> best;
    int best_rank = -1;
    uint64_t best_size = 0;
    LUID best_luid = {};
    std::string best_name;
    for (UINT i = 0; ; ++i) {
        IDXGIAdapter1 * raw = nullptr;
        if (FAILED(factory->EnumAdapters1(i, &raw))) {
            break;
        }
        std::unique_ptr<IDXGIAdapter1, dxgi_release> adapter(raw);
        if (index && i != requested) {
            continue;
        }
        DXGI_ADAPTER_DESC1 desc;
        if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            continue;
        }
        char name[4 * 128 + 1] = {};
        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, sizeof(name), nullptr, nullptr);
        const uint64_t size = desc.DedicatedVideoMemory;
        const uint64_t diff = size > device_total ? size - device_total : device_total - size;
        int rank = 0;
        if (!device_desc.empty() && device_desc == name) {
            rank = 2;
        } else if (desc.VendorId == 0x10de && device_total > 0 && diff <= device_total / 20) {
            rank = 1;
        }
        if (rank > best_rank || (rank == 0 && best_rank == 0 && size > best_size)) {
            best = std::move(adapter);
            best_name = name;
            best_size = size;
            best_luid = desc.AdapterLuid;
            best_rank = rank;
        }
        if (index) {
            break;
        }
    }
    if (index && !best) {
        LOG_WRN("vram: DXGI adapter %u is unavailable or is a software adapter\n", requested);
        return nullptr;
    }
    auto probe = std::make_unique<dxgi_vram_probe>();
    if (!best || FAILED(best->QueryInterface(IID_PPV_ARGS(&probe->adapter)))) {
        return nullptr;
    }
    probe->description = "adapter \"" + best_name + "\" (" + std::to_string(best_size / mib) + " MiB), probe dxgi";
    probe->dedicated = best_size;
    if (best_size) {
        wchar_t path[128];
        const unsigned high = unsigned(best_luid.HighPart), low = unsigned(best_luid.LowPart);
        std::swprintf(path, 128, L"\\GPU Adapter Memory(luid_0x%08X_0x%08X_phys_0)\\Dedicated Usage", high, low);
        probe->adapter_usage.open(path);
        std::swprintf(path, 128, L"\\GPU Process Memory(pid_%lu_luid_0x%08X_0x%08X_phys_0)\\Dedicated Usage", GetCurrentProcessId(), high, low);
        probe->process_usage.open(path);
    }
    probe->stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!probe->stop_event) {
        return nullptr;
    }
    probe->budget_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (probe->budget_event && FAILED(probe->adapter->RegisterVideoMemoryBudgetChangeNotificationEvent(probe->budget_event, &probe->cookie))) {
        CloseHandle(probe->budget_event);
        probe->budget_event = nullptr;
        probe->cookie = 0;
    }
    return probe;
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#endif

std::unique_ptr<common_vram_probe> common_vram_probe_init(
        const std::string & spec,
        const std::string & device_desc,
        uint64_t            device_total) {
    if (spec.compare(0, 5, "file:") == 0) {
        return std::make_unique<file_vram_probe>(spec.substr(5));
    }
#ifdef _WIN32
    if (spec == "dxgi") {
        return make_dxgi_probe(device_desc, device_total);
    }
#else
    (void) device_desc;
    (void) device_total;
#endif
    return nullptr;
}

static int64_t signed_difference(uint64_t a, uint64_t b) {
    if (a >= b) {
        return int64_t(std::min<uint64_t>(a - b, INT64_MAX));
    }
    return b - a > INT64_MAX ? INT64_MIN : -int64_t(b - a);
}

static bool physical_unreadable(const common_vram_info & info) {
    return info.phys_total != 0 && (info.phys_used == UINT64_MAX || info.phys_resident == UINT64_MAX);
}

static int64_t physical_headroom(const common_vram_info & info) {
    if (!info.phys_total) {
        return INT64_MAX;
    }
    if (physical_unreadable(info)) {
        return 0;
    }
    const uint64_t evicted = info.usage - std::min(info.usage, info.phys_resident);
    if (info.phys_total >= info.phys_used) {
        return signed_difference(info.phys_total - info.phys_used, evicted);
    }
    const uint64_t excess = info.phys_used - info.phys_total;
    return signed_difference(0, excess + std::min(evicted, UINT64_MAX - excess));
}

static void calibrate(const common_vram_governor_params & p, common_vram_governor_state & s,
                      const common_vram_info & info, size_t cache_cur, int64_t now_ms) {
    const uint64_t u0 = info.usage - std::min<uint64_t>(info.usage, cache_cur);
    if (s.t_start < 0) {
        s.t_start       = now_ms;
        s.budget_start  = info.budget;
        s.grow_hold_cur = p.grow_hold_ms;
    } else {
        const size_t step = p.step ? p.step : 256 * mib;
        const uint64_t budget_drop = s.budget_start - std::min(s.budget_start, info.budget);
        if (now_ms - s.t_start >= 600000 || u0 <= s.u0_max || u0 - s.u0_max <= 32 * mib || budget_drop > step) {
            return;
        }
    }
    s.u0_max = u0;
    const int64_t headroom = std::max<int64_t>(0, signed_difference(info.budget, info.usage));
    const int64_t reserve = (headroom / 4) * 3 + (headroom % 4) * 3 / 4;
    const int64_t hi = int64_t(std::min<uint64_t>(p.reserve, INT64_MAX));
    s.reserve_eff = size_t(std::clamp(reserve, std::min<int64_t>(128 * mib, hi), hi));
}

static size_t add_saturated(size_t a, size_t b) {
    return a + std::min(SIZE_MAX - a, b);
}

static size_t round_up_step(size_t v, size_t step) {
    if (step == 0 || v % step == 0) {
        return v;
    }
    return add_saturated(v, step - v % step);
}

static size_t round_down_step(size_t v, size_t step) {
    return step ? v - v % step : v;
}

size_t common_vram_governor_step(
        const common_vram_governor_params & p,
        common_vram_governor_state        & s,
        const common_vram_info            & info,
        size_t                              cache_cur,
        int64_t                             now_ms) {
    calibrate(p, s, info, cache_cur, now_ms);
    const size_t step = p.step ? p.step : 256 * mib;
    const size_t min_useful = std::min(p.min_useful, p.cache_max);
    const int64_t h = signed_difference(info.budget, info.usage);
    s.growth_blocked_by_phys = false;
    const bool resize_ready = s.t_last_resize < 0 || now_ms - s.t_last_resize >= 1000;
    if (h < int64_t(s.reserve_eff / 2) && cache_cur > p.cache_min && resize_ready) {
        int n = 1;
        if (s.t_last_shrink >= 0 && now_ms - s.t_last_shrink < 10000) {
            n = std::min(s.n_recent_shrinks, INT_MAX - 1) + 1;
        }
        const int shift = std::min(n - 1, 10);
        const size_t scaled = std::min<size_t>(step, (2ull << 30) >> shift) << shift;
        const size_t extra = scaled > step ? scaled - step : 0;
        // The positive difference can exceed INT64_MAX when headroom is negative.
        const uint64_t need = uint64_t(s.reserve_eff) - uint64_t(h);
        const size_t give = add_saturated(round_up_step(size_t(std::min<uint64_t>(need, cache_cur)), step), extra);
        size_t target = cache_cur > give ? round_down_step(cache_cur - give, step) : 0;
        if (target < min_useful) {
            target = 0;
        }
        target = std::max(target, p.cache_min);
        if (target < cache_cur) {
            if (s.t_last_grow >= 0 && now_ms - s.t_last_grow < 120000) {
                s.grow_hold_cur = std::min<int64_t>(s.grow_hold_cur, 300000) * 2;
                s.soft_cap = target;
                s.t_soft_cap = now_ms;
            }
            s.t_last_shrink = now_ms;
            s.t_last_resize = now_ms;
            s.n_recent_shrinks = n;
            s.t_room_since = -1;
            return target;
        }
    }

    const size_t cap = s.t_soft_cap >= 0 && now_ms - s.t_soft_cap < 600000 ? std::min(p.cache_max, s.soft_cap) : p.cache_max;
    const auto after_reserve = [&](int64_t headroom) {
        return headroom > int64_t(s.reserve_eff) ? uint64_t(headroom) - s.reserve_eff : uint64_t(0);
    };
    const auto has_room = [&](uint64_t room) {
        return cache_cur == 0 ? room >= std::max(min_useful, step) : room / 2 >= step;
    };
    const uint64_t room = after_reserve(std::min(h, physical_headroom(info)));
    const bool below_cap = cache_cur < cap && (cache_cur == 0 || cap - cache_cur >= step);
    s.growth_blocked_by_phys = below_cap && !has_room(room) && has_room(after_reserve(h)) && !physical_unreadable(info);
    if (below_cap && has_room(room)) {
        if (s.t_room_since < 0) {
            s.t_room_since = now_ms;
        }
        if (now_ms - s.t_room_since >= s.grow_hold_cur && (s.t_last_shrink < 0 || now_ms - s.t_last_shrink >= p.cooldown_ms)) {
            const size_t target = cache_cur + size_t(std::min<uint64_t>(cap - cache_cur, room - room % step));
            if (target > cache_cur) {
                s.t_last_grow = now_ms;
                s.t_last_resize = now_ms;
                s.t_room_since = -1;
                return target;
            }
        }
    } else {
        s.t_room_since = -1;
    }
    if (s.t_last_shrink >= 0 && now_ms - s.t_last_shrink > 600000) {
        s.grow_hold_cur = p.grow_hold_ms;
    }
    return cache_cur;
}

static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void start_observing(const common_vram_governor_params & p, common_vram_governor_state & s,
                            const common_vram_probe & probe, const common_vram_info & info, size_t cur, int64_t now) {
    calibrate(p, s, info, cur, now);
    LOG_INF("vram: elastic MoE cache: %s, cache %.0f MiB (min %.0f), reserve %.0f MiB (asked %.0f)\n",
            probe.describe().c_str(), double(cur) / mib, double(p.cache_min) / mib, double(s.reserve_eff) / mib, double(p.reserve) / mib);
}

common_vram_governor::common_vram_governor(
        const common_vram_governor_params & p,
        std::unique_ptr<common_vram_probe>  probe,
        size_t                              cache_cur,
        on_target_t                         on_target)
    : params(p), probe(std::move(probe)), on_target(std::move(on_target)), cache_cur_atom(cache_cur) {
    if (!this->on_target) {
        LOG_WRN("vram: empty target callback, disabling governor\n");
        return;
    }
    params.poll_ms = std::max(1, params.poll_ms);
    if (this->probe) {
        common_vram_info info;
        if (this->probe->query(info)) {
            start_observing(params, state, *this->probe, info, cache_cur, now_ms());
        } else {
            LOG_WRN("vram: cannot read %s\n", this->probe->describe().c_str());
        }
        worker = std::thread(&common_vram_governor::run, this);
    }
}

common_vram_governor::~common_vram_governor() {
    stop_flag.store(true);
    if (probe) {
        probe->cancel_wait();
    }
    if (worker.joinable()) {
        worker.join();
    }
}

void common_vram_governor::notify_resized(size_t cache_cur) {
    cache_cur_atom.store(cache_cur);
    pending.store(false);
}

void common_vram_governor::pause(bool value) {
    paused.store(value);
}

void common_vram_governor::run() {
    bool warned_query = state.t_start < 0;
    bool warned_phys = false;
    bool logged_phys_limit = false;
    int64_t t_phys_limit = -1, t_floor_warning = -1;
    int64_t t_post = -1;
    while (!stop_flag.load()) {
        probe->wait_change(params.poll_ms);
        if (stop_flag.load()) {
            break;
        }
        if (paused.load()) {
            continue;
        }
        common_vram_info info;
        if (!probe->query(info)) {
            state.t_room_since = -1;
            if (!warned_query) {
                LOG_WRN("vram: cannot read %s\n", probe->describe().c_str());
                warned_query = true;
            }
            continue;
        }
        warned_query = false;
        const int64_t now = now_ms();
        if (state.t_start < 0) {
            start_observing(params, state, *probe, info, cache_cur_atom.load(), now);
        }
        const int64_t h = signed_difference(info.budget, info.usage);
        const int64_t h_phys = physical_headroom(info);
        const bool unreadable = physical_unreadable(info);
        if (unreadable && !warned_phys) {
            LOG_WRN("vram: cannot read GPU memory counters, MoE cache growth is suspended\n");
        }
        warned_phys = unreadable;
        char phys_sample[160] = {};
        if (info.phys_total && !unreadable && common_log_get_verbosity_thold() >= LOG_LEVEL_DEBUG) {
            std::snprintf(phys_sample, sizeof(phys_sample), ", phys used %.0f, resident %.0f, headroom %.0f MiB",
                          double(info.phys_used) / mib, double(info.phys_resident) / mib, double(h_phys) / mib);
        }
        LOG_DBG("vram: budget %.0f, usage %.0f, shared %.0f, cache %.0f, headroom %.0f MiB%s\n",
                double(info.budget) / mib, double(info.usage) / mib, double(info.usage_shared) / mib,
                double(cache_cur_atom.load()) / mib, double(h) / mib, unreadable ? ", phys unreadable" : phys_sample);
        if (stop_flag.load() || paused.load() || (pending.load() && now - t_post < 10000)) {
            continue;
        }
        const size_t cur = cache_cur_atom.load();
        const int64_t manual = probe->manual_target();
        const int64_t room_since = state.t_room_since;
        const size_t target = manual >= 0 ? size_t(std::min<uint64_t>(manual, params.cache_max)) :
                                            common_vram_governor_step(params, state, info, cur, now);
        if (manual >= 0 || !state.growth_blocked_by_phys) {
            logged_phys_limit = false;
        } else if (!logged_phys_limit && (t_phys_limit < 0 || now - t_phys_limit >= 60000)) {
            LOG_INF("vram: headroom %.0f MiB in the budget but %.0f MiB in GPU memory, MoE cache stays at %.0f MiB\n",
                    double(h) / mib, double(h_phys) / mib, double(cur) / mib);
            logged_phys_limit = true;
            t_phys_limit = now;
        }
        if (h >= int64_t(state.reserve_eff / 2)) {
            state.warned_floor = false;
        } else if (h < 0 && cur <= params.cache_min && !state.warned_floor && (t_floor_warning < 0 || now - t_floor_warning >= 60000)) {
            LOG_WRN("vram: MoE cache at its minimum of %.0f MiB, still over budget by %.0f MiB: the KV cache and the weights cannot shrink at runtime\n",
                    double(cur) / mib, -double(h) / mib);
            state.warned_floor = true;
            t_floor_warning = now;
        }
        if (target == cur) {
            continue;
        }
        const double from = double(cur) / mib;
        const double to = double(target) / mib;
        if (stop_flag.load() || paused.load()) {
            continue;
        }
        pending.store(true);
        t_post = now;
        if (manual >= 0) {
            LOG_INF("vram: manual target -> MoE cache %.0f -> %.0f MiB\n", from, to);
        } else if (target < cur) {
            if (h < 0) {
                LOG_INF("vram: over budget by %.0f MiB (budget %.0f, usage %.0f) -> MoE cache %.0f -> %.0f MiB\n",
                        -double(h) / mib, double(info.budget) / mib, double(info.usage) / mib, from, to);
            } else {
                LOG_INF("vram: headroom %.0f MiB under the reserve of %.0f MiB (budget %.0f, usage %.0f) -> MoE cache %.0f -> %.0f MiB\n",
                        double(h) / mib, double(state.reserve_eff) / mib, double(info.budget) / mib, double(info.usage) / mib, from, to);
            }
            if (state.t_soft_cap == now) {
                LOG_INF("vram: shrink soon after growth, growth capped at %.0f MiB for 10 min, growth wait %.0f s\n",
                        double(state.soft_cap) / mib, double(state.grow_hold_cur) / 1000);
            }
        } else {
            LOG_INF("vram: %.0f MiB of headroom for %.0f s -> MoE cache %.0f -> %.0f MiB\n",
                    double(std::min(h, h_phys)) / mib, room_since < 0 ? 0.0 : double(now - room_since) / 1000, from, to);
        }
        on_target(target);
    }
}
