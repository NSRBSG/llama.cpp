#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>

struct common_vram_info {
    uint64_t budget       = 0; // bytes the OS lets this process keep in local device memory
    uint64_t usage        = 0; // local bytes committed by this process
    uint64_t usage_shared = 0; // non-local bytes, including CUDA pinned host memory; for diagnostics only
    uint64_t phys_total    = 0;          // dedicated device memory; zero if not applicable
    uint64_t phys_used     = UINT64_MAX; // resident bytes across all processes; UINT64_MAX if unreadable
    uint64_t phys_resident = UINT64_MAX; // resident bytes of this process; UINT64_MAX if unreadable
};

struct common_vram_probe {
    virtual ~common_vram_probe() = default;
    virtual bool query(common_vram_info & info) = 0;
    virtual bool wait_change(int timeout_ms) = 0;  // true if the budget changed; DXGI coalesces events before returning
    virtual void cancel_wait() {}                  // wakes wait_change() early on shutdown
    virtual int64_t manual_target() { return -1; } // >= 0: manual cache size override in bytes
    virtual std::string describe() const = 0;
};

// spec: "dxgi" (Windows) or "file:<path>"; returns nullptr if unavailable
std::unique_ptr<common_vram_probe> common_vram_probe_init(
        const std::string & spec,
        const std::string & device_desc,
        uint64_t            device_total);

struct common_vram_governor_params {
    size_t  cache_max    = 0;             // --moe-cache-mib
    size_t  cache_min    = 0;             // --moe-cache-min-mib
    size_t  reserve      = 768ull << 20;  // --moe-cache-reserve-mib
    size_t  step         = 256ull << 20;  // LLAMA_MOE_CACHE_ELASTIC_STEP_MIB
    size_t  min_useful   = 1024ull << 20; // LLAMA_MOE_CACHE_ELASTIC_MIN_USEFUL_MIB
    int64_t grow_hold_ms = 30000;         // LLAMA_MOE_CACHE_ELASTIC_GROW_HOLD_S * 1000
    int64_t cooldown_ms  = 60000;
    int     poll_ms      = 1000;          // LLAMA_MOE_CACHE_ELASTIC_POLL_MS
};

struct common_vram_governor_state {
    size_t   reserve_eff      = 0;
    uint64_t u0_max           = 0;
    uint64_t budget_start     = 0;
    int64_t  t_start          = -1;
    int64_t  t_last_resize    = -1;
    int64_t  t_last_shrink    = -1;
    int      n_recent_shrinks = 0;
    int64_t  t_last_grow      = -1;
    int64_t  t_room_since     = -1;
    int64_t  grow_hold_cur    = 0;
    size_t   soft_cap         = 0;
    int64_t  t_soft_cap       = -1;
    bool     warned_floor     = false;
    bool     growth_blocked_by_phys = false;
};

// apply optional LLAMA_MOE_CACHE_ELASTIC_* env overrides to params and probe_spec
void common_vram_governor_apply_env(common_vram_governor_params & p, std::string & probe_spec);

// pure decision function for one sample; returns desired cache size in bytes
size_t common_vram_governor_step(
        const common_vram_governor_params & p,
        common_vram_governor_state        & s,
        const common_vram_info            & info,
        size_t                              cache_cur,
        int64_t                             now_ms);

class common_vram_governor {
public:
    // on_target runs on the monitor thread. Do not destroy this governor inside the callback.
    // A callback already in progress may finish after pause(true) returns.
    using on_target_t = std::function<void(size_t target)>;

    common_vram_governor(
            const common_vram_governor_params & p,
            std::unique_ptr<common_vram_probe>  probe,
            size_t                              cache_cur,
            on_target_t                         on_target);
    ~common_vram_governor();

    common_vram_governor(const common_vram_governor &) = delete;
    common_vram_governor & operator=(const common_vram_governor &) = delete;

    // Here and in the constructor, cache_cur is the last accepted cache budget in bytes, or 0 if released.
    void notify_resized(size_t cache_cur);
    void pause(bool value);

private:
    void run();

    common_vram_governor_params        params;
    std::unique_ptr<common_vram_probe> probe;
    on_target_t                        on_target;

    std::atomic<bool>   stop_flag{false};
    std::atomic<bool>   paused{false};
    std::atomic<size_t> cache_cur_atom{0};
    std::atomic<bool>   pending{false};

    common_vram_governor_state state;
    std::thread worker;
};
