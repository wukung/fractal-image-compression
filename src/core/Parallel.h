#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

namespace fic::detail {

// Runs task(0) ... task(count - 1) concurrently, using the calling thread for
// task(0), and waits for all of them. The first exception thrown by any task is
// rethrown on the calling thread. If the system cannot start enough threads, the
// calling thread also runs the rest, so this never fails by itself.
template <typename Task>
void runWorkers(int count, const Task& task) {
    std::exception_ptr firstError;
    std::mutex errorMutex;
    const auto guarded = [&](int index) noexcept {
        try {
            task(index);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(errorMutex);
            if (!firstError) {
                firstError = std::current_exception();
            }
        }
    };

    std::vector<std::thread> threads;
    int started = 1;
    if (count > 1) {
        try {
            threads.reserve(static_cast<std::size_t>(count) - 1);
            for (; started < count; ++started) {
                threads.emplace_back(guarded, started);
            }
        } catch (const std::bad_alloc&) {
        } catch (const std::system_error&) {
        }
    }
    if (count > 0) {
        guarded(0);
    }
    for (int index = started; index < count; ++index) {
        guarded(index);
    }
    for (auto& thread : threads) {
        thread.join();
    }
    if (firstError) {
        std::rethrow_exception(firstError);
    }
}

// Starting a thread costs tens of microseconds, so each one should get at least
// this many pixels of work.
inline constexpr std::size_t kMinPixelsPerThread = 32u * 1024u;

// Splits [0, rows) into contiguous chunks and calls fn(begin, end) for each.
// `threads` <= 0 means one per hardware thread. fn must only write data owned by
// its own rows. Throws only what fn throws.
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
    runWorkers(static_cast<int>(count), [&](int i) {
        fn(boundary(static_cast<std::size_t>(i)), boundary(static_cast<std::size_t>(i) + 1));
    });
}

} // namespace fic::detail
