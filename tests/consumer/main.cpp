#include <cstdio>

#include <tinyinfer/tinyinfer.hpp>

int main() {
    tinyinfer::Sampler sampler({.temperature = 0});
    const float logits[] = {0, 2, 1};
    std::printf("token %d\n", sampler.sample(logits));
    return sampler.sample(logits) == 1 ? 0 : 1;
}
