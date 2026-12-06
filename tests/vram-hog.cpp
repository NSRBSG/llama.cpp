#include "vram-governor.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

static constexpr size_t mib = 1u << 20;

struct vram_hog_options {
    size_t size_mib = 0;
    size_t step_mib = 256;
    int step_ms = 200;
    int hold_s = 60;
    int touch_ms = 0;
    bool watch = false;
};

static void usage(FILE * out) {
    std::fputs("Usage: vram-hog (--mib N [--touch-ms N] | --watch) [--step-mib 256] [--step-ms 200] [--hold-s 60] [--help]\n"
               "  --mib N   Allocate N MiB on the first ggml GPU, then hold it for --hold-s seconds.\n"
               "  --touch-ms N   Write all buffers every N ms while holding and report pass times each second (default: 0, off).\n"
               "  --watch   Report the DXGI budget and change events each second. Times are Unix milliseconds.\n", out);
}

static bool parse_args(int argc, char ** argv, vram_hog_options & opts) {
    bool has_touch = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--watch") {
            opts.watch = true;
            continue;
        }
        if (++i == argc) {
            return false;
        }
        const std::string_view value = argv[i];
        const auto end = value.data() + value.size();
        uint64_t n;
        const auto result = std::from_chars(value.data(), end, n);
        if (result.ec != std::errc() || result.ptr != end) {
            return false;
        }
        if (arg == "--mib" || arg == "--step-mib") {
            if (n == 0 || n > SIZE_MAX / mib) {
                return false;
            }
            if (arg == "--mib") {
                opts.size_mib = size_t(n);
            } else {
                opts.step_mib = size_t(n);
            }
        } else if (arg == "--step-ms" || arg == "--hold-s" || arg == "--touch-ms") {
            if (n > INT_MAX) {
                return false;
            }
            if (arg == "--step-ms") {
                opts.step_ms = int(n);
            } else if (arg == "--touch-ms") {
                has_touch = true;
                opts.touch_ms = int(n);
            } else {
                opts.hold_s = int(n);
            }
        } else {
            return false;
        }
    }
    return (opts.watch != (opts.size_mib > 0)) && !(opts.watch && has_touch);
}

static bool print_sample(common_vram_probe & probe, const char * event, const char * prefix = "", size_t allocated = 0, double ms = 0.0) {
    common_vram_info info;
    if (!probe.query(info)) {
        std::fputs("vram-hog: DXGI memory query failed\n", stderr);
        return false;
    }
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    if (allocated) {
        std::printf("allocated_mib=%.2f step_ms=%.1f ", double(allocated) / mib, ms);
    }
    std::printf("%stime_ms=%" PRId64 " budget_mib=%.2f usage_mib=%.2f shared_mib=%.2f", prefix, now,
                double(info.budget) / mib, double(info.usage) / mib, double(info.usage_shared) / mib);
    if (info.phys_used != UINT64_MAX) {
        std::printf(" phys_used_mib=%.2f", double(info.phys_used) / mib);
    }
    if (info.phys_resident != UINT64_MAX) {
        std::printf(" resident_mib=%.2f", double(info.phys_resident) / mib);
    }
    std::puts(event);
    std::fflush(stdout);
    return true;
}

static int watch_budget(common_vram_probe & probe, int hold_s) {
    using namespace std::chrono;
    auto next = steady_clock::now();
    for (int i = 0; i < hold_s; ++i) {
        next += seconds(1);
        bool event = false;
        auto left = ceil<milliseconds>(next - steady_clock::now());
        while (left.count() > 0 && probe.wait_change(int(left.count()))) {
            event = true;
            left = ceil<milliseconds>(next - steady_clock::now());
        }
        if (!print_sample(probe, event ? " event=yes" : " event=no")) {
            return 1;
        }
    }
    return 0;
}

static ggml_backend_dev_t first_gpu() {
    ggml_backend_load_all();
    auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

static size_t print_device_memory(ggml_backend_dev_t dev, const char * phase, size_t allocated) {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    std::printf("%s: free_mib=%.2f total_mib=%.2f allocated_mib=%.2f\n", phase, double(free) / mib, double(total) / mib,
                double(allocated) / mib);
    std::fflush(stdout);
    return total;
}

static bool touch_buffers(const vram_hog_options & opts, const std::vector<ggml_backend_buffer_ptr> & buffers, common_vram_probe & probe) {
    using namespace std::chrono;
    const auto start = steady_clock::now();
    const auto end = start + seconds(opts.hold_s);
    const auto interval = milliseconds(opts.touch_ms);
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false, done = false;
    int passes = 0;
    double total_ms = 0, max_ms = 0;

    // Keep sampling the budget even if a single GPU pass stalls.
    std::thread worker([&] {
        std::unique_lock<std::mutex> lock(mutex);
        uint8_t value = 1;
        auto next = start + interval;
        while (next < end && !cv.wait_until(lock, next, [&] { return stop; })) {
            const auto begin = steady_clock::now();
            if (begin >= end) {
                break;
            }
            lock.unlock();
            for (const auto & buffer : buffers) {
                ggml_backend_buffer_clear(buffer.get(), value);
            }
            const double ms = duration<double, std::milli>(steady_clock::now() - begin).count();
            lock.lock();
            ++value;
            ++passes;
            total_ms += ms;
            max_ms = std::max(max_ms, ms);
            next = begin + interval;
        }
        done = true;
        cv.notify_one();
    });

    bool ok = true;
    std::unique_lock<std::mutex> lock(mutex);
    for (auto tick = start + seconds(1); ; tick += seconds(1)) {
        if (cv.wait_until(lock, tick, [&] { return tick > end && done; }) && passes == 0) {
            break;
        }
        char prefix[128];
        std::snprintf(prefix, sizeof(prefix), "passes=%d mean_ms=%.2f max_ms=%.2f ", passes, passes ? total_ms / passes : 0.0, max_ms);
        passes = 0;
        total_ms = max_ms = 0;
        lock.unlock();
        ok = print_sample(probe, "", prefix);
        lock.lock();
        if (!ok) {
            stop = true;
            cv.notify_one();
            break;
        }
    }
    lock.unlock();
    worker.join();
    return ok;
}

static int allocate(const vram_hog_options & opts, ggml_backend_dev_t dev, common_vram_probe & probe) {
    using namespace std::chrono;
    const auto buft = ggml_backend_dev_buffer_type(dev);
    std::vector<ggml_backend_buffer_ptr> buffers;
    size_t allocated = 0;
    size_t left = opts.size_mib;
    while (left > 0) {
        const size_t chunk = std::min(left, opts.step_mib);
        const auto start = steady_clock::now();
        ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(buft, chunk * mib));
        if (!buffer) {
            std::fprintf(stderr, "vram-hog: cannot allocate %zu MiB\n", chunk);
            print_device_memory(dev, "allocation failed", allocated);
            return 1;
        }
        ggml_backend_buffer_clear(buffer.get(), 0);
        const double ms = duration<double, std::milli>(steady_clock::now() - start).count();
        allocated += ggml_backend_buffer_get_size(buffer.get());
        buffers.push_back(std::move(buffer));
        if (!print_sample(probe, "", "", allocated, ms)) {
            return 1;
        }
        left -= chunk;
        if (left) {
            std::this_thread::sleep_for(milliseconds(opts.step_ms));
        }
    }
    print_device_memory(dev, "after allocation", allocated);
    std::printf("holding for %d s\n", opts.hold_s);
    std::fflush(stdout);
    if (opts.touch_ms > 0) {
        if (!touch_buffers(opts, buffers, probe)) {
            return 1;
        }
    } else {
        std::this_thread::sleep_for(seconds(opts.hold_s));
    }
    buffers.clear();
    print_device_memory(dev, "released", 0);
    return 0;
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--help") {
            usage(stdout);
            return 0;
        }
    }
    vram_hog_options opts;
    if (!parse_args(argc, argv, opts)) {
        usage(stderr);
        return 1;
    }
    ggml_backend_dev_t dev = nullptr;
    std::string desc;
    size_t total = 0;
    if (!opts.watch) {
        dev = first_gpu();
        if (!dev) {
            std::fputs("vram-hog: allocation requires a ggml GPU or integrated GPU device\n", stderr);
            return 1;
        }
        if (const char * name = ggml_backend_dev_description(dev)) {
            desc = name;
        }
        total = print_device_memory(dev, "before allocation", 0);
    }
    auto probe = common_vram_probe_init("dxgi", desc, total);
    if (!probe) {
        std::fputs("vram-hog: DXGI memory budget probe unavailable\n", stderr);
        return 1;
    }
    std::puts(probe->describe().c_str());
    std::fflush(stdout);
    return opts.watch ? watch_budget(*probe, opts.hold_s) : allocate(opts, dev, *probe);
}
