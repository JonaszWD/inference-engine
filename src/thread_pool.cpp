#include "thread_pool.hpp"

#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace tinyinfer {
namespace {

void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("isb");  // a longer pause than "yield" on most cores
#endif
}

constexpr int kSpins = 4000;

}  // namespace

ThreadPool::ThreadPool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    stopping_ = true;
    epoch_.fetch_add(1, std::memory_order_release);
    epoch_.notify_all();
    for (std::thread& worker : workers_) worker.join();
}

void ThreadPool::run(std::size_t count, std::size_t grain, Task task, void* context) {
    task_ = task;
    context_ = context;
    count_ = count;
    grain_ = std::max<std::size_t>(grain, 1);
    next_.store(0, std::memory_order_relaxed);
    running_.store(workers_.size(), std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_release);  // publishes everything above
    epoch_.notify_all();

    take_chunks();

    // Every worker has to check in, even if it found no chunk left. Otherwise a
    // late one could still read the fields above while the next run() sets them.
    for (int spins = 0; running_.load(std::memory_order_acquire) != 0; ++spins) {
        if (spins < kSpins) {
            cpu_pause();
        } else {
            std::this_thread::yield();
        }
    }
}

void ThreadPool::take_chunks() noexcept {
    for (;;) {
        const std::size_t begin = next_.fetch_add(grain_, std::memory_order_relaxed);
        if (begin >= count_) return;
        task_(context_, begin, std::min(begin + grain_, count_));
    }
}

void ThreadPool::worker_loop() {
    // The pool starts at epoch 0. Reading epoch_ here instead would lose a
    // region started before this thread got going.
    unsigned seen = 0;
    for (;;) {
        for (int spins = 0; spins < kSpins && epoch_.load(std::memory_order_relaxed) == seen;
             ++spins) {
            cpu_pause();
        }
        epoch_.wait(seen, std::memory_order_acquire);
        // run() waits for all workers, so the epoch cannot advance twice.
        ++seen;
        if (stopping_) return;
        take_chunks();
        running_.fetch_sub(1, std::memory_order_release);
    }
}

}  // namespace tinyinfer
