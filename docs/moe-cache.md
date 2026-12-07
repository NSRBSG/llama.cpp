# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB. `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file. So when the mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O (`O_DIRECT` on Linux, unbuffered overlapped reads on Windows) on 8 threads into a ring of pinned slots (64 MiB per GPU), and uploads each slot as soon as its read is done, so that the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to experts that are mmap'd (the default load mode). Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap, `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O whatever the model size.

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Elastic cache sizing

With `llama-server`, add `--moe-cache-elastic` to a nonzero `--moe-cache-mib` to let other programs use the GPU memory held by the expert cache. The server shrinks the cache when GPU memory is tight and can grow it back up to the initial budget. Automatic monitoring uses DXGI on Windows. On other platforms the flag alone leaves monitoring off.

| Argument | Effect |
|---|---|
| `--moe-cache-elastic` / `--no-moe-cache-elastic` | Enable or disable elastic sizing (default off, `LLAMA_ARG_MOE_CACHE_ELASTIC`). |
| `--moe-cache-min-mib N` | Minimum cache budget, up to the initial budget (default 0 MiB, `LLAMA_ARG_MOE_CACHE_MIN_MIB`). |
| `--moe-cache-reserve-mib N` | Requested GPU memory headroom (default 768 MiB, `LLAMA_ARG_MOE_CACHE_RESERVE_MIB`). The monitor adjusts the reserve to available memory. |

Headroom is the local GPU memory budget minus this process's local usage. When the local budget fits in the adapter's dedicated memory, growth on Windows also requires enough physical headroom after accounting for the server's evicted memory. The monitor reads resident usage from the `GPU Adapter Memory` and `GPU Process Memory` performance counters. If it cannot read either counter, it logs a warning and suspends growth until both are readable. By default, growth requires 30 seconds of continuous headroom and at least 60 seconds since the last shrink. If the cache shrinks within 2 minutes of growing, the growth wait doubles, up to 10 minutes. The smaller size caps growth for 10 minutes. If releasing the whole cache is still insufficient, the server keeps running at reduced speed. The KV cache and model weights cannot shrink at runtime.

Each resize discards all cached experts. Decode slows briefly as the cache warms up again. During prefill, the resize waits for the current batch (`-b`) to finish. On one 12 GB GPU, rebuilding a roughly 5 GiB cache took about 0.1 seconds. Decode with a cache below 1 GiB could be slower than decode without a cache, which is why `LLAMA_MOE_CACHE_ELASTIC_MIN_USEFUL_MIB` defaults to 1024.

On Windows, the OS can evict an idle server's GPU memory without lowering its budget. The idle server holds off on growing the cache while other programs use that memory. The cache then shrinks in the first few seconds of the next request. With `--sleep-idle-seconds`, a server waking under memory pressure first recreates the full cache, then shrinks it.

Use a physical batch size of at least 64 (`-ub 64` or higher). With a smaller batch, the first decode after releasing the cache can enlarge the GPU compute buffer. Each resize rewrites the trace file when `LLAMA_MOE_CACHE_TRACE` is set and recreates the read threads and buffers when direct I/O is active.

The cache also keeps experts in the part of the GPU compute buffer that only large batches use. A cache that is released completely cannot do that. With a small minimum, for example `--moe-cache-min-mib 128`, the compute buffer still holds experts while another program has the rest of the memory. On one 12 GB GPU this gave 49-53 t/s instead of 40-44 t/s next to a program that took 4 GiB. The cost was one pause of 1.5-2.7 seconds in the output while the cache shrank.

| Environment variable | Effect |
|---|---|
| `LLAMA_MOE_CACHE_ELASTIC_PROBE` | Budget source. Defaults to `dxgi` on Windows. For testing, `file:<path>` reads `budget_mib`, `usage_mib`, `shared_mib` and an optional `target_mib` override as one `key=value` per line. The shared value is for diagnostics only. |
| `LLAMA_MOE_CACHE_ELASTIC_ADAPTER` | Zero-based DXGI adapter index. Set it when multiple GPUs have the same model name. An invalid index logs a warning and disables monitoring. |
| `LLAMA_MOE_CACHE_ELASTIC_STEP_MIB` | Resize step in MiB (default 256, minimum 16). |
| `LLAMA_MOE_CACHE_ELASTIC_MIN_USEFUL_MIB` | Smallest useful cache in MiB. When a shrink goes below this size, the server requests the configured minimum (default threshold 1024, minimum 0). |
| `LLAMA_MOE_CACHE_ELASTIC_GROW_HOLD_S` | Seconds of continuous headroom before growth (default 30, minimum 1). |
| `LLAMA_MOE_CACHE_ELASTIC_POLL_MS` | Budget polling interval in milliseconds (default 1000, minimum 50). DXGI budget changes can wake the monitor earlier, at most about 10 event-driven reads per second. |

## Expert skipping (experimental)

`LLAMA_MOE_SKIP_TAU=F` skips, for each token, the selected experts that are not in the cache and whose router weight is at most the share `F` of the sum of the weights of the token. The weights of the other experts of the token are scaled so that the sum stays the same. It is off by default (unset or 0). `F` is limited to `0.99 / n_expert_used`, so the expert with the largest weight always stays.

**The output is not the exact output of the model.** The effect on quality is not measured.

An expert that is already in the cache is not skipped: it costs no upload and no CPU work, and at a batch of 1 token the expert matmuls on the device are not the bottleneck. So skipping only removes cache misses, and it helps the most with a small cache.

For this reason the share is scaled by the part of the cache that was given back: the share in use is `F * (1 - size / --moe-cache-mib)`. At the full size of the cache nothing is skipped and the output is exact. Skipping starts when the cache shrinks (`--moe-cache-elastic`, or `llama_moe_cache_resize()`), and a cache with a fixed size never skips.

`LLAMA_MOE_SKIP_ALWAYS=1` uses the share `F` at any size of the cache, so a cache with a fixed size also skips. With a large cache there are few misses to remove, and the read of the router weights can cost more than the removed misses (about 3% slower decode in one measurement with a cache of 5 GiB). An expert that is skipped is not uploaded, so it stays out of the cache while its weight stays low.

Only the layers that read their experts from the MoE cache skip (batches of up to 32 tokens, so decode). There a skipped expert is not uploaded and not computed, on the device or on the CPU. Large batches (prompt processing) and layers without the cache are computed exactly. The statistics of the MoE cache, logged when the context is freed, show the share of skipped experts.

For tests, `LLAMA_MOE_SKIP_GRAPH=1` uses the share `F` at any cache size, also changes the router weights in the graphs that do not read the cache (all experts are still computed) and also skips the experts that are in the cache, so that `test-llama-archs` can compare the cache to a reference.

Skipping stays off for a layer with expert biases, a norm after the experts, LoRA adapters or scale tensors on its experts, when the router weights apply before the experts, and for the architectures that rescale the input of the down projection (Mistral 4, Mellum, Flint, Laguna).
