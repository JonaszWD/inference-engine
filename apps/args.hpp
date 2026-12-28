// Minimal "--name value" parser shared by the programs.
#pragma once

#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <tinyinfer/session.hpp>

class Args {
public:
    // `options` take a value, `flags` do not. Everything else is positional.
    Args(int argc, char** argv, const std::set<std::string>& options,
         const std::set<std::string>& flags) {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (flags.contains(arg)) {
                values_[arg] = "1";
            } else if (options.contains(arg)) {
                if (i + 1 == argc) throw std::invalid_argument(arg + " needs a value");
                values_[arg] = argv[++i];
            } else if (arg.starts_with("--")) {
                throw std::invalid_argument("unknown option " + arg);
            } else {
                positional_.push_back(arg);
            }
        }
    }

    const std::vector<std::string>& positional() const { return positional_; }
    bool has(const std::string& name) const { return values_.contains(name); }

    std::string text(const std::string& name, const std::string& fallback) const {
        const auto it = values_.find(name);
        return it == values_.end() ? fallback : it->second;
    }

    // Accepts non-negative numbers only; no option needs anything else.
    double number(const std::string& name, double fallback) const {
        if (!has(name)) return fallback;
        const std::string value = text(name, "");
        std::size_t used = 0;
        double result = -1;
        try {
            result = std::stod(value, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != value.size() || !(result >= 0 && result <= 1e9)) {
            throw std::invalid_argument(name + ": invalid number '" + value + "'");
        }
        return result;
    }

    int integer(const std::string& name, int fallback) const {
        const double value = number(name, fallback);
        if (value != static_cast<int>(value)) {
            throw std::invalid_argument(name + " needs a whole number");
        }
        return static_cast<int>(value);
    }

    tinyinfer::Backend backend() const {
        const std::string name = text("--backend", "simd");
        if (name == "naive") return tinyinfer::Backend::naive;
        if (name == "blocked") return tinyinfer::Backend::blocked;
        if (name == "simd") return tinyinfer::Backend::simd;
        throw std::invalid_argument("--backend must be naive, blocked or simd");
    }

private:
    std::map<std::string, std::string> values_;
    std::vector<std::string> positional_;
};
