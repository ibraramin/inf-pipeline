// tools/oracle/dequant.cpp — GGML dequantization golden generator.
//
// Reads a raw block fixture (a slice of GGUF tensor bytes) and writes the f32
// dequantization produced by llama.cpp's own type traits (`to_float`), so the
// engine's scalar reference kernels can be differential-tested against the
// pinned oracle instead of a reimplementation of it.
//
// Build: scripts/fixtures.sh compiles this against the pinned llama.cpp
// checkout. The oracle record in models/manifest.json pins the commit.
//
// Usage: dequant --type q4_K|q6_K --in RAW.bin --n ELEMENTS --out GOLDEN.f32.bin

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool parse_type(const std::string & name, enum ggml_type & type) {
    if (name == "q4_K") {
        type = GGML_TYPE_Q4_K;
        return true;
    }
    if (name == "q6_K") {
        type = GGML_TYPE_Q6_K;
        return true;
    }
    std::fprintf(stderr, "dequant: unknown type '%s' (q4_K, q6_K)\n", name.c_str());
    return false;
}

bool read_file(const std::string & path, std::vector<uint8_t> & data) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "dequant: cannot read %s\n", path.c_str());
        return false;
    }
    data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::string type_name;
    std::string in_path;
    std::string out_path;
    long long n_values = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "dequant: missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--type") {
            type_name = next("--type");
        } else if (arg == "--in") {
            in_path = next("--in");
        } else if (arg == "--out") {
            out_path = next("--out");
        } else if (arg == "--n") {
            n_values = std::atoll(next("--n"));
        } else {
            std::fprintf(stderr, "dequant: unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    if (type_name.empty() || in_path.empty() || out_path.empty() || n_values <= 0) {
        std::fprintf(stderr,
                     "usage: dequant --type q4_K|q6_K --in RAW.bin --n ELEMENTS "
                     "--out GOLDEN.f32.bin\n");
        return 2;
    }

    enum ggml_type type;
    if (!parse_type(type_name, type)) return 2;
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) {
        std::fprintf(stderr, "dequant: type %s has no to_float trait\n", type_name.c_str());
        return 1;
    }
    if (n_values % traits->blck_size != 0) {
        std::fprintf(stderr, "dequant: %lld values is not a multiple of block size %lld\n",
                     n_values, static_cast<long long>(traits->blck_size));
        return 2;
    }

    std::vector<uint8_t> raw;
    if (!read_file(in_path, raw)) return 1;
    const size_t expected =
        static_cast<size_t>(n_values / traits->blck_size) * traits->type_size;
    if (raw.size() != expected) {
        std::fprintf(stderr, "dequant: %s has %zu bytes, expected %zu for %lld values\n",
                     in_path.c_str(), raw.size(), expected, n_values);
        return 1;
    }

    std::vector<float> golden(static_cast<size_t>(n_values), 0.0f);
    traits->to_float(raw.data(), golden.data(), n_values);

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "dequant: cannot write %s\n", out_path.c_str());
        return 1;
    }
    out.write(reinterpret_cast<const char *>(golden.data()),
              static_cast<std::streamsize>(golden.size() * sizeof(float)));
    if (!out) {
        std::fprintf(stderr, "dequant: write failed for %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(stderr, "dequant: %s %lld values -> %s\n", type_name.c_str(), n_values,
                 out_path.c_str());
    return 0;
}
