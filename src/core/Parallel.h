#pragma once

#include <algorithm>
#include <cstddef>
#include <system_error>
#include <thread>
#include <vector>

namespace fic::detail {

// Starting a thread costs tens of microseconds, so each one should get at least
// this many pixels of work.
inline constexpr std::size_t kMinPixelsPerThread = 32u * 1024u;

// Splits [0, rows) into contiguous chunks and calls fn(begin, end) for each, using
// the calling thread for the first chunk. `threads` <= 0 means one per hardware
// thread. fn must not throw and must only write data owned by its own rows.
template <typename Fn>
void parallelRows(int rows, std::size_t pixelsPerRow, int threads, const Fn& fn) {
    if (rows <= 0) {
        return;
    }
    const std::size_t limit = threads > 0
        ? static_cast<std::size_t>(threads)
        : std::max<std::size_t>(1u, std::thread::hardware_concurrency());
    const std::size_t pixels = static_cast<std::size_t>(rows) * pixelsPerRow;
    const std::size_t count = std::clamp<std::size_t>(
        pixels / kMinPixelsPerThread, 1u, std::min(limit, static_cast<std::size_t>(rows)));

    const auto boundary = [&](std::size_t i) {
        return static_cast<int>(static_cast<std::size_t>(rows) * i / count);
    };
    std::vector<std::thread> workers;
    workers.reserve(count - 1);
    std::size_t started = 1;
    try {
        for (; started < count; ++started) {
            workers.emplace_back([&fn, begin = boundary(started), end = boundary(started + 1)] { fn(begin, end); });
        }
    } catch (const std::system_error&) {
        // Out of threads: the calling thread handles the remaining chunks below.
    }
    fn(0, boundary(1));
    if (started < count) {
        fn(boundary(started), rows);
    }
    for (auto& worker : workers) {
        worker.join();
    }
}

} // namespace fic::detail
