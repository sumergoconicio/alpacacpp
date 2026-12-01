/*
 * File: tools/clairic-head/clairic_head_test.cpp
 * Purpose: Standalone native ggml test executable (`llama-clairic-head`) for
 *          verifying the Cloudflare Clairic Flash companion head GGUF against
 *          Stage 1/2 frozen hidden states and Stage 1 fixture layout.
 *
 * CLI usage:
 *   llama-clairic-head \
 *     --head-gguf <path/to/clairic-flash-head-{f32,q8_0}.gguf> \
 *     --states-bin <path/to/synthetic_states_f32.bin> \
 *     --fixture-json <path/to/fixture.json> \
 *     [--lm-head-safetensors <path/to/model.safetensors-00001-of-00004.safetensors>] \
 *     [--lm-head-bf16] \
 *     [--device cpu|cuda] \
 *     [--threads <N>] \
 *     --out-dir <output_directory> \
 *     [--dump-intermediates]
 */

#include "clairic_head.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

/**
 * Print command-line usage instructions to stderr.
 */
void print_usage(const char * prog) {
    std::cerr
        << "Usage: " << prog << " [options]\n"
        << "  --head-gguf <path>            Companion Clairic head GGUF (required)\n"
        << "  --states-bin <path>           Raw FP32 hidden states [seq_len, hidden_size] (required)\n"
        << "  --fixture-json <path>         Stage 1 fixture.json with parsed_layout (required)\n"
        << "  --lm-head-safetensors <path>  Optional shard containing BF16 lm_head.weight\n"
        << "  --lm-head-key <name>          Tensor key in safetensors (default: lm_head.weight)\n"
        << "  --lm-head-bf16                Round slot_states to BF16 before vocab matmul (Baseline B)\n"
        << "  --device <cpu|cuda>           ggml backend device (default: cpu)\n"
        << "  --threads <N>                 CPU thread count (default: 8)\n"
        << "  --out-dir <dir>               Output directory for .bin, manifest.json, trace.json (required)\n"
        << "  --dump-intermediates          Also dump all named intermediate tensors\n";
}

/**
 * Read a raw FP32 binary file and verify its exact element count.
 */
bool read_states_bin(const std::string & path, int64_t expected_numel, std::vector<float> & out, std::string & err) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "Failed to open states binary: " + path;
        return false;
    }
    const std::streamsize nbytes = in.tellg();
    const std::streamsize expected_bytes = static_cast<std::streamsize>(expected_numel * static_cast<int64_t>(sizeof(float)));
    if (nbytes != expected_bytes) {
        err = "States binary size mismatch: got " + std::to_string(nbytes) +
              " bytes, expected " + std::to_string(expected_bytes) + " bytes";
        return false;
    }
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(expected_numel));
    in.read(reinterpret_cast<char *>(out.data()), nbytes);
    if (!in) {
        err = "Failed reading states binary: " + path;
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::string head_gguf;
    std::string states_bin;
    std::string fixture_json;
    std::string lm_head_safetensors;
    std::string lm_head_key = "lm_head.weight";
    std::string device = "cpu";
    std::string out_dir;
    int  n_threads = 8;
    bool lm_head_bf16 = false;
    bool dump_intermediates = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--head-gguf") {
            head_gguf = next_val("--head-gguf");
        } else if (arg == "--states-bin") {
            states_bin = next_val("--states-bin");
        } else if (arg == "--fixture-json") {
            fixture_json = next_val("--fixture-json");
        } else if (arg == "--lm-head-safetensors") {
            lm_head_safetensors = next_val("--lm-head-safetensors");
        } else if (arg == "--lm-head-key") {
            lm_head_key = next_val("--lm-head-key");
        } else if (arg == "--lm-head-bf16") {
            lm_head_bf16 = true;
        } else if (arg == "--device") {
            device = next_val("--device");
        } else if (arg == "--threads") {
            n_threads = std::atoi(next_val("--threads").c_str());
        } else if (arg == "--out-dir") {
            out_dir = next_val("--out-dir");
        } else if (arg == "--dump-intermediates") {
            dump_intermediates = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (head_gguf.empty() || states_bin.empty() || fixture_json.empty() || out_dir.empty()) {
        std::cerr << "Error: --head-gguf, --states-bin, --fixture-json, and --out-dir are required.\n";
        print_usage(argv[0]);
        return 2;
    }

    std::string err;
    clairic::clairic_head_layout layout;
    int64_t seq_len = 0;
    int64_t hidden_size = 0;
    if (!clairic::clairic_load_layout_from_fixture_json(fixture_json, &layout, &seq_len, &hidden_size, &err)) {
        std::cerr << "Fixture load error: " << err << "\n";
        return 1;
    }

    std::vector<float> hidden;
    if (!read_states_bin(states_bin, seq_len * hidden_size, hidden, err)) {
        std::cerr << "States load error: " << err << "\n";
        return 1;
    }

    clairic::clairic_head_model model;
    if (!model.load(head_gguf, device, n_threads, &err)) {
        std::cerr << "Head GGUF load error: " << err << "\n";
        return 1;
    }

    clairic::clairic_lm_head_view lm_view;
    const clairic::clairic_lm_head_view * lm_ptr = nullptr;
    if (!lm_head_safetensors.empty()) {
        if (!clairic::clairic_load_lm_head_safetensors(lm_head_safetensors, lm_head_key, &lm_view, &err)) {
            std::cerr << "lm_head safetensors load error: " << err << "\n";
            return 1;
        }
        lm_ptr = &lm_view;
    }

    clairic::clairic_head_outputs outputs;
    if (!model.forward(
            hidden.data(), seq_len, hidden_size, layout,
            lm_ptr, lm_head_bf16, dump_intermediates, &outputs, &err)) {
        clairic::clairic_free_lm_head_view(&lm_view);
        std::cerr << "Head forward error: " << err << "\n";
        return 1;
    }

    if (!clairic::clairic_dump_outputs(out_dir, outputs, dump_intermediates, &err)) {
        clairic::clairic_free_lm_head_view(&lm_view);
        std::cerr << "Output dump error: " << err << "\n";
        return 1;
    }

    clairic::clairic_free_lm_head_view(&lm_view);

    int q8_ops = 0, f32_ops = 0;
    for (const auto & op : outputs.trace.mul_mat_ops) {
        if (op.native_q8_0) ++q8_ops; else ++f32_ops;
    }

    std::cout << "llama-clairic-head OK\n"
              << "  gguf:              " << outputs.trace.gguf_path << "\n"
              << "  gguf_sha256:       " << outputs.trace.gguf_sha256 << "\n"
              << "  precision_profile: " << outputs.trace.precision_profile << "\n"
              << "  backend:           " << outputs.trace.backend_name << "\n"
              << "  tensors:           " << outputs.trace.tensor_count
              << " (q8_0=" << outputs.trace.q8_tensor_count
              << ", f32=" << outputs.trace.f32_tensor_count << ")\n"
              << "  mul_mat_ops:       " << outputs.trace.mul_mat_ops.size()
              << " (native_q8_0=" << q8_ops << ", f32=" << f32_ops << ", widened=0)\n"
              << "  raw_outputs:       " << (outputs.raw_f32.size() + outputs.raw_i64.size()) << "\n"
              << "  intermediates:     " << outputs.intermediates_f32.size() << "\n"
              << "  timings_ms:        forward=" << outputs.trace.forward_states_ms
              << " slots=" << outputs.trace.answer_slot_states_ms
              << " read_slots=" << outputs.trace.read_slots_ms
              << " total=" << outputs.trace.total_ms << "\n"
              << "  out_dir:           " << out_dir << "\n";
    return 0;
}
