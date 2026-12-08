// tools/oracle/logits.cpp — llama.cpp logits/token dump for the parity gate.
//
// Mode A (logits): read pre-tokenized id lines, decode each case, and write
// per-position logits in the binary format read by
// scripts/parity/compare_logits.py:
//
//   "INFL" u32 version=1 u32 n_cases
//   per case: u32 n_pos, u32 n_vocab, f32[n_pos * n_vocab]  (little-endian)
//
// Mode B (tokenize): read one string per line, write space-separated ids.
//
// Build: scripts/parity.sh compiles this against the pinned llama.cpp checkout
// (CPU-only). The oracle record in models/manifest.json pins the commit.

#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string model;
    std::string ids;
    std::string ids_file;
    std::string strings_file;
    std::string out;
    bool tokenize = false;
    bool whole_file = false;
    int threads = 8;
    int n_ctx = 512;
    // Parity cases are short, but the chat prompt and debugging cases can
    // exceed 64 tokens; the default batch covers a full short prompt.
    int n_batch = 256;
};

void usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  logits --model M --ids 1,2,3 --out F [--threads N] [--n-ctx N]\n"
                 "  logits --model M --ids-file F --out F [--threads N] [--n-ctx N]\n"
                 "  logits --model M --strings-file F --tokenize --out F [--whole-file]\n");
}

bool parse(int argc, char ** argv, Args & args, std::string & error) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                error = std::string("missing value for ") + flag;
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--model") {
            const char * v = next("--model");
            if (!v) return false;
            args.model = v;
        } else if (arg == "--ids") {
            const char * v = next("--ids");
            if (!v) return false;
            args.ids = v;
        } else if (arg == "--ids-file") {
            const char * v = next("--ids-file");
            if (!v) return false;
            args.ids_file = v;
        } else if (arg == "--strings-file") {
            const char * v = next("--strings-file");
            if (!v) return false;
            args.strings_file = v;
        } else if (arg == "--out") {
            const char * v = next("--out");
            if (!v) return false;
            args.out = v;
        } else if (arg == "--tokenize") {
            args.tokenize = true;
        } else if (arg == "--whole-file") {
            args.whole_file = true;
        } else if (arg == "--threads") {
            const char * v = next("--threads");
            if (!v) return false;
            args.threads = std::atoi(v);
        } else if (arg == "--n-ctx") {
            const char * v = next("--n-ctx");
            if (!v) return false;
            args.n_ctx = std::atoi(v);
        } else {
            error = "unknown argument " + arg;
            return false;
        }
    }
    if (args.model.empty()) {
        error = "--model is required";
        return false;
    }
    if (args.out.empty()) {
        error = "--out is required";
        return false;
    }
    if (args.tokenize) {
        if (args.strings_file.empty()) {
            error = "--tokenize needs --strings-file";
            return false;
        }
    } else if (args.ids.empty() && args.ids_file.empty()) {
        error = "logits mode needs --ids or --ids-file";
        return false;
    }
    if (args.whole_file && !args.tokenize) {
        error = "--whole-file is only valid with --tokenize";
        return false;
    }
    if (args.n_batch > args.n_ctx) args.n_batch = args.n_ctx;
    return true;
}

std::vector<std::string> read_lines(const std::string & path, std::string & error) {
    std::ifstream in(path);
    if (!in) {
        error = "cannot read " + path;
        return {};
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

std::vector<llama_token> parse_ids(const std::string & line) {
    std::vector<llama_token> ids;
    std::string current;
    for (const char ch : line) {
        if (ch == ',' || std::isspace(static_cast<unsigned char>(ch))) {
            if (!current.empty()) {
                ids.push_back(static_cast<llama_token>(std::stoi(current)));
                current.clear();
            }
        } else {
            current.push_back(ch);
        }
    }
    if (!current.empty()) ids.push_back(static_cast<llama_token>(std::stoi(current)));
    return ids;
}

void log_quiet(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    }
}

int run_tokenize(const Args & args, const llama_vocab * vocab, std::string & error) {
    std::vector<std::string> lines;
    if (args.whole_file) {
        // One string: the whole file, bytes verbatim (used for rendered ChatML,
        // which contains newlines that a line format would lose).
        std::ifstream in(args.strings_file, std::ios::binary);
        if (!in) {
            error = "cannot read " + args.strings_file;
            return 1;
        }
        lines.emplace_back(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    } else {
        lines = read_lines(args.strings_file, error);
        if (!error.empty()) return 1;
    }
    if (lines.empty()) {
        error = "no input strings";
        return 1;
    }
    std::ofstream out(args.out);
    if (!out) {
        error = "cannot write " + args.out;
        return 1;
    }
    for (const auto & line : lines) {
        std::vector<llama_token> tokens(line.size() + 16);
        int32_t n = llama_tokenize(vocab, line.data(), static_cast<int32_t>(line.size()),
                                   tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
        if (n < 0) {
            tokens.resize(static_cast<size_t>(-n));
            n = llama_tokenize(vocab, line.data(), static_cast<int32_t>(line.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
        }
        if (n < 0) {
            error = "llama_tokenize failed";
            return 1;
        }
        for (int32_t i = 0; i < n; ++i) {
            if (i) out << ' ';
            out << tokens[static_cast<size_t>(i)];
        }
        out << '\n';
    }
    std::fprintf(stderr, "oracle: tokenized %zu strings -> %s\n", lines.size(), args.out.c_str());
    return 0;
}

int run_logits(const Args & args, llama_model * model, const llama_vocab * vocab,
               std::string & error) {
    std::vector<std::vector<llama_token>> cases;
    if (!args.ids.empty()) cases.push_back(parse_ids(args.ids));
    if (!args.ids_file.empty()) {
        const auto lines = read_lines(args.ids_file, error);
        if (!error.empty()) return 1;
        if (lines.empty()) {
            error = "empty ids file";
            return 1;
        }
        for (const auto & line : lines) cases.push_back(parse_ids(line));
    }
    if (cases.empty()) {
        error = "no cases";
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(args.n_ctx);
    cparams.n_batch = static_cast<uint32_t>(args.n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(args.n_batch);
    cparams.n_seq_max = 1;
    cparams.n_threads = args.threads;
    cparams.n_threads_batch = args.threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.no_perf = true;
    cparams.embeddings = false;
    cparams.offload_kqv = false;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        error = "failed to create llama context";
        return 1;
    }

    std::FILE * out = std::fopen(args.out.c_str(), "wb");
    if (!out) {
        error = "cannot write " + args.out;
        llama_free(ctx);
        return 1;
    }
    const uint32_t version = 1;
    const uint32_t count = static_cast<uint32_t>(cases.size());
    std::fwrite("INFL", 1, 4, out);
    std::fwrite(&version, sizeof version, 1, out);
    std::fwrite(&count, sizeof count, 1, out);

    llama_batch batch = llama_batch_init(static_cast<int32_t>(cparams.n_batch), 0, 1);
    int rc = 0;
    for (size_t c = 0; c < cases.size() && rc == 0; ++c) {
        const auto & ids = cases[c];
        if (ids.empty() || static_cast<int>(ids.size()) > static_cast<int>(cparams.n_batch)) {
            error = "a case is empty or exceeds the batch size";
            rc = 1;
            break;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = static_cast<int32_t>(ids.size());
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = ids[static_cast<size_t>(i)];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            error = "llama_decode failed";
            rc = 1;
            break;
        }
        const uint32_t n_pos = static_cast<uint32_t>(ids.size());
        const uint32_t nv = static_cast<uint32_t>(n_vocab);
        std::fwrite(&n_pos, sizeof n_pos, 1, out);
        std::fwrite(&nv, sizeof nv, 1, out);
        for (uint32_t p = 0; p < n_pos; ++p) {
            const float * logits = llama_get_logits_ith(ctx, static_cast<int32_t>(p));
            if (!logits) {
                error = "missing logits";
                rc = 1;
                break;
            }
            std::fwrite(logits, sizeof(float), static_cast<size_t>(nv), out);
        }
        if (rc == 0) {
            const float * last = llama_get_logits_ith(ctx, static_cast<int32_t>(n_pos - 1));
            int best = 0;
            for (int i = 1; i < n_vocab; ++i) {
                if (last[i] > last[best]) best = i;
            }
            std::fprintf(stderr, "oracle case %zu: %u positions, argmax %d\n", c, n_pos, best);
        }
    }
    std::fclose(out);
    llama_batch_free(batch);
    llama_free(ctx);
    return rc;
}

} // namespace

int main(int argc, char ** argv) {
    Args args;
    std::string error;
    if (!parse(argc, argv, args, error)) {
        std::fprintf(stderr, "logits: %s\n", error.c_str());
        usage();
        return 1;
    }

    llama_log_set(log_quiet, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(args.model.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "logits: failed to load %s\n", args.model.c_str());
        llama_backend_free();
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const int rc = args.tokenize ? run_tokenize(args, vocab, error)
                                 : run_logits(args, model, vocab, error);

    llama_model_free(model);
    llama_backend_free();
    if (rc != 0) std::fprintf(stderr, "logits: %s\n", error.c_str());
    return rc;
}
