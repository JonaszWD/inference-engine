#include "thread_pool.hpp"

#include <chrono>
#include <thread>
#include <vector>

#include "check.hpp"

using tinyinfer::ThreadPool;

TEST(every_item_runs_exactly_once) {
    for (const int threads : {1, 2, 4}) {
        ThreadPool pool(threads);
        CHECK(pool.size() == threads);
        for (const std::size_t count : {0UL, 1UL, 7UL, 1000UL}) {
            for (const std::size_t grain : {1UL, 3UL, 5000UL}) {
                std::vector<int> hits(count, 0);
                pool.parallel_for(count, grain, [&](std::size_t begin, std::size_t end) {
                    for (std::size_t i = begin; i < end; ++i) ++hits[i];
                });
                for (const int h : hits) CHECK(h == 1);
            }
        }
    }
}

TEST(many_short_regions) {
    ThreadPool pool(4);
    std::vector<int> totals(16, 0);
    for (int round = 0; round < 20000; ++round) {
        pool.parallel_for(totals.size(), 1, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) ++totals[i];
        });
    }
    for (const int t : totals) CHECK(t == 20000);
}

TEST(wakes_up_after_sleeping) {
    ThreadPool pool(3);
    for (int round = 0; round < 5; ++round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::vector<int> hits(100, 0);
        pool.parallel_for(100, 1, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) ++hits[i];
        });
        for (const int h : hits) CHECK(h == 1);
    }
}

int main() { return check::run_all(); }
