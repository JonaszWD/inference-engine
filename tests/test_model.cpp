#include <tinyinfer/model.hpp>

#include <algorithm>
#include <fstream>
#include <stdexcept>

#include "check.hpp"
#include "tiny_model.hpp"

using namespace tinyinfer;

TEST(reads_config_and_weights) {
    for (const bool tied : {true, false}) {
        const Model model = tiny_model(tied);
        CHECK(model.config().dim == 40);
        CHECK(model.config().head_dim() == 10);
        CHECK(model.config().kv_dim() == 20);
        CHECK(model.config().vocab_size == 301);
        CHECK(!model.quantized());
        CHECK((model.classifier().f32 == model.embedding().f32) == tied);
        CHECK(model.layer(1).wk.rows == 20);
        CHECK(model.layer(1).w2.cols == 70);
    }
}

TEST(matrices_are_where_the_format_puts_them) {
    const Model model = tiny_model();
    const float* start = model.embedding().f32;
    const std::size_t dim = 40;
    std::size_t offset = 301 * dim;
    CHECK(model.layer(0).attention_norm == start + offset);
    offset += 2 * dim;
    CHECK(model.layer(0).wq.f32 == start + offset);
    CHECK(model.layer(1).wq.f32 == start + offset + dim * dim);
    offset += 2 * dim * dim;
    CHECK(model.layer(0).wk.f32 == start + offset);
}

TEST(quantized_file_round_trip) {
    for (const bool tied : {true, false}) {
        const Model quantized = tiny_model(tied).quantize();
        const TempFile file;
        quantized.save(file.path());
        const Model loaded = Model::load(file.path());
        CHECK(loaded.quantized());
        CHECK(loaded.weight_bytes() == quantized.weight_bytes());
        const MatrixView& a = quantized.classifier();
        const MatrixView& b = loaded.classifier();
        CHECK(std::equal(a.q8, a.q8 + a.rows * a.stride(), b.q8));
        CHECK(std::equal(a.scales, a.scales + a.rows * a.groups(), b.scales));
        CHECK(std::equal(quantized.final_norm(), quantized.final_norm() + 40, loaded.final_norm()));
        CHECK_THROWS(loaded.quantize(), std::logic_error);
    }
}

TEST(rejects_bad_files) {
    CHECK_THROWS(Model::load("/does/not/exist"), std::runtime_error);
    const TempFile file;
    std::ofstream(file.path()) << "this is not a model, but it is long enough for a header";
    CHECK_THROWS(Model::load(file.path()), std::runtime_error);

    write_checkpoint(file.path(), kTinyConfig, true);
    std::filesystem::resize_file(file.path(), std::filesystem::file_size(file.path()) - 1);
    CHECK_THROWS(Model::load(file.path()), std::runtime_error);

    const Model model = tiny_model();
    CHECK_THROWS(model.save(file.path()), std::logic_error);
    model.quantize().save(file.path());
    std::filesystem::resize_file(file.path(), 60);
    CHECK_THROWS(Model::load(file.path()), std::runtime_error);
}

int main() { return check::run_all(); }
