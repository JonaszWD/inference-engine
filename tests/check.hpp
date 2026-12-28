// A very small test framework, so that the project builds without downloads.
#pragma once

#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace check {

struct Test {
    std::string name;
    std::function<void()> body;
};

inline std::vector<Test>& tests() {
    static std::vector<Test> all;
    return all;
}
inline int failures = 0;

struct Register {
    Register(const char* name, std::function<void()> body) { tests().push_back({name, std::move(body)}); }
};

inline void report(bool ok, const char* file, int line, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cerr << file << ':' << line << ": failed: " << what << '\n';
}

inline int run_all() {
    for (const Test& test : tests()) {
        const int before = failures;
        try {
            test.body();
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "unexpected exception: " << error.what() << '\n';
        }
        std::cout << (failures == before ? "ok    " : "FAILED ") << test.name << '\n';
    }
    return failures == 0 ? 0 : 1;
}

}  // namespace check

#define TEST(name)                                          \
    static void name();                                     \
    static const check::Register register_##name(#name, name); \
    static void name()

#define CHECK(condition) check::report((condition), __FILE__, __LINE__, #condition)

#define CHECK_NEAR(a, b, tolerance)                                                       \
    do {                                                                                  \
        const double check_a = (a);                                                       \
        const double check_b = (b);                                                       \
        check::report(std::fabs(check_a - check_b) <= (tolerance), __FILE__, __LINE__,    \
                      #a " = " + std::to_string(check_a) + ", " #b " = " +                \
                          std::to_string(check_b));                                       \
    } while (false)

#define CHECK_THROWS(expression, exception)                                      \
    do {                                                                         \
        bool check_caught = false;                                               \
        try {                                                                    \
            (void)(expression);                                                  \
        } catch (const exception&) {                                             \
            check_caught = true;                                                 \
        }                                                                        \
        check::report(check_caught, __FILE__, __LINE__, #expression " throws " #exception); \
    } while (false)
