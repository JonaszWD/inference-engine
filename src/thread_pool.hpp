// Fork-join thread pool for very short parallel regions.
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

namespace tinyinfer {

// One matrix multiply takes tens of microseconds, about as long as waking a
// sleeping thread. Workers therefore spin briefly between regions and only
// sleep when no work arrives for a while.
class ThreadPool {
public:
    explicit ThreadPool(int threads);  // including the calling thread
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls body(begin, end) on chunks of [0, count) of at most `grain` items
    // and returns when all are done. Chunks are handed out dynamically, so slow
    // cores get fewer of them. `body` must not throw or call parallel_for.
    template <class Body>
    void parallel_for(std::size_t count, std::size_t grain, Body&& body) {
        if (workers_.empty() || count <= grain) {
            if (count > 0) body(std::size_t{0}, count);
            return;
        }
        using Plain = std::remove_reference_t<Body>;
        run(count, grain, [](void* context, std::size_t begin, std::size_t end) {
            (*static_cast<Plain*>(context))(begin, end);
        }, const_cast<void*>(static_cast<const void*>(std::addressof(body))));
    }

private:
    using Task = void (*)(void* context, std::size_t begin, std::size_t end);

    void run(std::size_t count, std::size_t grain, Task task, void* context);
    void take_chunks() noexcept;
    void worker_loop();

    // Written by run() before epoch_ is advanced, read by workers after.
    Task task_ = nullptr;
    void* context_ = nullptr;
    std::size_t count_ = 0;
    std::size_t grain_ = 1;
    bool stopping_ = false;

    // Separate cache lines: these are written by different threads.
    alignas(128) std::atomic<std::size_t> next_{0};
    alignas(128) std::atomic<unsigned> epoch_{0};
    alignas(128) std::atomic<std::size_t> running_{0};
    std::vector<std::thread> workers_;
};

}  // namespace tinyinfer
