#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

#if defined(__has_include)
#if __has_include("xrt/xrt_bo.h")
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#elif __has_include("experimental/xrt_bo.h")
#include "experimental/xrt_bo.h"
#include "experimental/xrt_device.h"
#include "experimental/xrt_kernel.h"
#else
#error "XRT C++ headers were not found"
#endif
#else
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#endif

namespace fs = std::filesystem;

using i32 = std::int32_t;

static constexpr const char* KERNEL_NAME = "bert_base_top";
static constexpr std::size_t KERNEL_ARG_COUNT = 25;

static constexpr int NUM_LAYERS = 12;
static constexpr int SEQ_LEN = 128;
static constexpr int HIDDEN = 768;
static constexpr int FFN_DIM = 3072;
static constexpr int NUM_HEADS = 12;
static constexpr int HEAD_DIM = 64;
static constexpr int PACK_SIZE = 16;
static constexpr int TOKEN_WORDS = 6144;

static constexpr std::size_t VOCAB_SIZE = 30522;
static constexpr std::size_t MAX_POSITION = 512;
static constexpr std::size_t NUM_TOKEN_TYPES = 2;
static constexpr std::chrono::milliseconds KERNEL_TIMEOUT_MS{600000};

static constexpr std::size_t INPUT_COUNT = SEQ_LEN;
static constexpr std::size_t OUTPUT_FLOAT_COUNT =
    static_cast<std::size_t>(SEQ_LEN) * static_cast<std::size_t>(HIDDEN);
static constexpr std::size_t WORD_EMB_FLOAT_COUNT = VOCAB_SIZE * static_cast<std::size_t>(HIDDEN);
static constexpr std::size_t POS_EMB_FLOAT_COUNT = MAX_POSITION * static_cast<std::size_t>(HIDDEN);
static constexpr std::size_t SEG_EMB_FLOAT_COUNT = NUM_TOKEN_TYPES * static_cast<std::size_t>(HIDDEN);
static constexpr std::size_t HIDDEN_FLOAT_COUNT = HIDDEN;
static constexpr std::size_t ATTN_WEIGHT_FLOAT_COUNT =
    static_cast<std::size_t>(HIDDEN) * static_cast<std::size_t>(HIDDEN);
static constexpr std::size_t ATTN_BIAS_FLOAT_COUNT = HIDDEN;
static constexpr std::size_t FFN_UP_WEIGHT_FLOAT_COUNT =
    static_cast<std::size_t>(HIDDEN) * static_cast<std::size_t>(FFN_DIM);
static constexpr std::size_t FFN_UP_BIAS_FLOAT_COUNT = FFN_DIM;
static constexpr std::size_t FFN_DOWN_WEIGHT_FLOAT_COUNT =
    static_cast<std::size_t>(FFN_DIM) * static_cast<std::size_t>(HIDDEN);
static constexpr std::size_t FFN_DOWN_BIAS_FLOAT_COUNT = HIDDEN;

static_assert(NUM_HEADS * HEAD_DIM == HIDDEN, "NUM_HEADS * HEAD_DIM must equal HIDDEN");
static_assert(PACK_SIZE * TOKEN_WORDS == OUTPUT_FLOAT_COUNT,
              "PACK_SIZE * TOKEN_WORDS must equal SEQ_LEN * HIDDEN");

static const std::array<const char*, KERNEL_ARG_COUNT> kArgNames = {
    "input_ids",
    "token_type_ids",
    "attention_mask",
    "token_emb",
    "pos_emb",
    "seg_emb",
    "emb_gamma",
    "emb_beta",
    "attn_q_w_all",
    "attn_q_b_all",
    "attn_k_w_all",
    "attn_k_b_all",
    "attn_v_w_all",
    "attn_v_b_all",
    "attn_o_w_all",
    "attn_o_b_all",
    "attn_norm_gamma_all",
    "attn_norm_beta_all",
    "ffn_up_w_all",
    "ffn_up_b_all",
    "ffn_down_w_all",
    "ffn_down_b_all",
    "ffn_norm_gamma_all",
    "ffn_norm_beta_all",
    "output_hidden"
};

#define LOG_INFO(msg)    std::cout << "[INFO]    " << msg << '\n'
#define LOG_SUCCESS(msg) std::cout << "[SUCCESS] " << msg << '\n'
#define LOG_ERROR(msg)   std::cerr << "[ERROR]   " << msg << '\n'

struct OutputStats {
    double min_v = 0.0;
    double max_v = 0.0;
    double mean_v = 0.0;
    double rms_v = 0.0;
    double l1_v = 0.0;
    double checksum = 0.0;
};

struct Timings {
    double file_load_ms = 0.0;
    double bo_alloc_ms = 0.0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_ms = 0.0;
};

static std::string now_string()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    char buf[64] = {};
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm_buf);
    return std::string(buf);
}

static std::string hostname_string()
{
#if defined(__linux__)
    char buf[256] = {};
    if (gethostname(buf, sizeof(buf) - 1) == 0) {
        return std::string(buf);
    }
#endif
#if defined(_WIN32)
    const char* env_host = std::getenv("COMPUTERNAME");
    if (env_host) {
        return std::string(env_host);
    }
#endif
    const char* env_host = std::getenv("HOSTNAME");
    return env_host ? std::string(env_host) : std::string("unknown");
}

static std::string format_double(double value, int precision = 3)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

static std::string human_bytes(std::size_t bytes)
{
    static constexpr double KiB = 1024.0;
    static constexpr double MiB = KiB * 1024.0;
    static constexpr double GiB = MiB * 1024.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= static_cast<std::size_t>(GiB)) {
        oss << (static_cast<double>(bytes) / GiB) << " GiB";
    } else if (bytes >= static_cast<std::size_t>(MiB)) {
        oss << (static_cast<double>(bytes) / MiB) << " MiB";
    } else if (bytes >= static_cast<std::size_t>(KiB)) {
        oss << (static_cast<double>(bytes) / KiB) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

template <typename T>
static std::size_t byte_size(const std::vector<T>& values)
{
    return values.size() * sizeof(T);
}

template <typename T>
static void read_binary_exact(const fs::path& path, T* dst, std::size_t element_count)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream.is_open()) {
        throw std::runtime_error("Cannot open required file: " + path.string());
    }

    const auto end_pos = stream.tellg();
    if (end_pos < 0) {
        throw std::runtime_error("Cannot determine file size: " + path.string());
    }

    const std::size_t file_bytes = static_cast<std::size_t>(end_pos);
    const std::size_t expected_bytes = element_count * sizeof(T);
    if (file_bytes != expected_bytes) {
        std::ostringstream oss;
        oss << "Size mismatch for " << path.filename().string()
            << ": got " << file_bytes << " bytes, expected " << expected_bytes
            << " bytes";
        throw std::runtime_error(oss.str());
    }

    stream.seekg(0, std::ios::beg);
    if (!stream.read(reinterpret_cast<char*>(dst),
                     static_cast<std::streamsize>(expected_bytes))) {
        throw std::runtime_error("Read failure for file: " + path.string());
    }
}

template <typename T>
static std::vector<T> load_binary_exact(const fs::path& path, std::size_t element_count)
{
    std::vector<T> data(element_count);
    read_binary_exact(path, data.data(), element_count);
    return data;
}

template <typename T>
static std::vector<T> load_layered_binary_exact(const fs::path& weights_dir,
                                                const char* pattern,
                                                std::size_t per_layer_count,
                                                int layer_count = NUM_LAYERS)
{
    std::vector<T> data(static_cast<std::size_t>(layer_count) * per_layer_count);
    char filename[128] = {};

    for (int layer = 0; layer < layer_count; ++layer) {
        std::snprintf(filename, sizeof(filename), pattern, layer);
        read_binary_exact(weights_dir / filename,
                          data.data() + static_cast<std::size_t>(layer) * per_layer_count,
                          per_layer_count);
    }

    return data;
}

template <typename T>
static void write_bo_from_vector(xrt::bo& bo, const std::vector<T>& host_data)
{
    T* mapped = bo.map<T*>();
    std::copy(host_data.begin(), host_data.end(), mapped);
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

static void save_binary_exact(const fs::path& path, const std::vector<float>& data)
{
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }

    std::ofstream stream(path, std::ios::binary);
    if (!stream.is_open()) {
        throw std::runtime_error("Cannot create output file: " + path.string());
    }

    stream.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(byte_size(data)));
    if (!stream) {
        throw std::runtime_error("Write failure for output file: " + path.string());
    }
}

static std::string preview_floats(const std::vector<float>& data, std::size_t count)
{
    std::ostringstream oss;
    oss << "[ ";
    const std::size_t limit = std::min(count, data.size());
    for (std::size_t i = 0; i < limit; ++i) {
        oss << std::fixed << std::setprecision(6) << data[i];
        if (i + 1 != limit) {
            oss << ' ';
        } else {
            oss << ' ';
        }
    }
    oss << ']';
    return oss.str();
}

template <typename T>
static std::string preview_integral(const std::vector<T>& data, std::size_t count)
{
    std::ostringstream oss;
    oss << "[ ";
    const std::size_t limit = std::min(count, data.size());
    for (std::size_t i = 0; i < limit; ++i) {
        oss << data[i];
        if (i + 1 != limit) {
            oss << ' ';
        } else {
            oss << ' ';
        }
    }
    oss << ']';
    return oss.str();
}

static OutputStats compute_output_stats(const std::vector<float>& data)
{
    OutputStats stats;
    if (data.empty()) {
        return stats;
    }

    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    long double sum = 0.0L;
    long double sum_sq = 0.0L;
    long double l1 = 0.0L;
    long double checksum = 0.0L;

    for (std::size_t i = 0; i < data.size(); ++i) {
        const double x = static_cast<double>(data[i]);
        min_v = std::min(min_v, x);
        max_v = std::max(max_v, x);
        sum += x;
        sum_sq += x * x;
        l1 += std::fabs(x);
        checksum += (static_cast<long double>(i) + 1.0L) * x;
    }

    stats.min_v = min_v;
    stats.max_v = max_v;
    stats.mean_v = static_cast<double>(sum / static_cast<long double>(data.size()));
    stats.rms_v = std::sqrt(static_cast<double>(sum_sq / static_cast<long double>(data.size())));
    stats.l1_v = static_cast<double>(l1);
    stats.checksum = static_cast<double>(checksum);
    return stats;
}

static xrt::bo allocate_arg_bo(const xrt::device& device,
                               const xrt::kernel& kernel,
                               int arg_index,
                               std::size_t bytes)
{
    return xrt::bo(device, bytes, xrt::bo::flags::normal, kernel.group_id(arg_index));
}

static std::string state_to_string(ert_cmd_state state)
{
    switch (state) {
    case ERT_CMD_STATE_COMPLETED:
        return "COMPLETED";
    case ERT_CMD_STATE_TIMEOUT:
        return "TIMEOUT";
    case ERT_CMD_STATE_ERROR:
        return "ERROR";
    case ERT_CMD_STATE_ABORT:
        return "ABORT";
    default: {
        std::ostringstream oss;
        oss << "UNKNOWN(" << static_cast<int>(state) << ")";
        return oss.str();
    }
    }
}

static fs::path executable_dir(const char* argv0)
{
    fs::path exe_path(argv0 ? argv0 : "");
    if (exe_path.empty()) {
        return fs::current_path();
    }

    if (exe_path.is_relative()) {
        exe_path = fs::absolute(exe_path);
    }

    if (exe_path.has_parent_path()) {
        return exe_path.parent_path();
    }

    return fs::current_path();
}

static void write_report(const fs::path& report_path,
                         const fs::path& xclbin_path,
                         const fs::path& weights_dir,
                         const fs::path& output_path,
                         const std::string& host_name,
                         const std::string& device_name,
                         const std::array<int, KERNEL_ARG_COUNT>& group_ids,
                         const std::array<std::size_t, KERNEL_ARG_COUNT>& arg_bytes,
                         int real_tokens,
                         const Timings& timings,
                         const OutputStats& output_stats,
                         const std::vector<float>& output_hidden)
{
    std::ofstream report(report_path);
    if (!report.is_open()) {
        throw std::runtime_error("Cannot create report file: " + report_path.string());
    }

    const std::size_t total_h2d_bytes =
        std::accumulate(arg_bytes.begin(), arg_bytes.begin() + (KERNEL_ARG_COUNT - 1), std::size_t{0});
    const std::size_t total_d2h_bytes = arg_bytes.back();

    report << "============================================================\n";
    report << "BERT FPGA EXECUTION REPORT\n";
    report << "============================================================\n";
    report << "Generated at        : " << now_string() << '\n';
    report << "Host                : " << host_name << '\n';
    report << "Device              : " << device_name << '\n';
    report << "Kernel              : " << KERNEL_NAME << '\n';
    report << "Argument count      : " << KERNEL_ARG_COUNT << '\n';
    report << '\n';

    report << "Run configuration\n";
    report << "-----------------\n";
    report << "xclbin             : " << fs::absolute(xclbin_path) << '\n';
    report << "weights_dir        : " << fs::absolute(weights_dir) << '\n';
    report << "output.bin         : " << fs::absolute(output_path) << '\n';
    report << "report.txt         : " << fs::absolute(report_path) << '\n';
    report << "NUM_LAYERS         : " << NUM_LAYERS << '\n';
    report << "SEQ_LEN            : " << SEQ_LEN << '\n';
    report << "HIDDEN             : " << HIDDEN << '\n';
    report << "FFN_DIM            : " << FFN_DIM << '\n';
    report << "NUM_HEADS          : " << NUM_HEADS << '\n';
    report << "HEAD_DIM           : " << HEAD_DIM << '\n';
    report << "PACK_SIZE          : " << PACK_SIZE << '\n';
    report << "TOKEN_WORDS        : " << TOKEN_WORDS << '\n';
    report << "Real tokens        : " << real_tokens << '\n';
    report << "Kernel timeout     : " << KERNEL_TIMEOUT_MS.count() << " ms\n";
    report << '\n';

    report << "Kernel group_id / buffer bytes\n";
    report << "------------------------------\n";
    for (std::size_t i = 0; i < KERNEL_ARG_COUNT; ++i) {
        report << std::setw(2) << i << "  "
               << std::left << std::setw(22) << kArgNames[i]
               << " group_id=" << std::setw(3) << group_ids[i]
               << " bytes=" << arg_bytes[i]
               << " (" << human_bytes(arg_bytes[i]) << ")\n";
    }
    report << '\n';

    report << "Transfer summary\n";
    report << "----------------\n";
    report << "Total H2D bytes      : " << total_h2d_bytes << " (" << human_bytes(total_h2d_bytes) << ")\n";
    report << "Total D2H bytes      : " << total_d2h_bytes << " (" << human_bytes(total_d2h_bytes) << ")\n";
    report << '\n';

    report << "Timing summary\n";
    report << "--------------\n";
    report << "File loading         : " << format_double(timings.file_load_ms, 3) << " ms\n";
    report << "BO allocation        : " << format_double(timings.bo_alloc_ms, 3) << " ms\n";
    report << "Host to device sync  : " << format_double(timings.h2d_ms, 3) << " ms\n";
    report << "Kernel execution     : " << format_double(timings.kernel_ms, 3) << " ms\n";
    report << "Device to host sync  : " << format_double(timings.d2h_ms, 3) << " ms\n";
    report << "End-to-end total     : " << format_double(timings.total_ms, 3) << " ms\n";
    report << '\n';

    report << "Output validation\n";
    report << "-----------------\n";
    report << "Output elements      : " << output_hidden.size() << '\n';
    report << "Output bytes         : " << byte_size(output_hidden) << " (" << human_bytes(byte_size(output_hidden)) << ")\n";
    report << "Min                  : " << format_double(output_stats.min_v, 8) << '\n';
    report << "Max                  : " << format_double(output_stats.max_v, 8) << '\n';
    report << "Mean                 : " << format_double(output_stats.mean_v, 8) << '\n';
    report << "RMS                  : " << format_double(output_stats.rms_v, 8) << '\n';
    report << "L1 norm              : " << format_double(output_stats.l1_v, 8) << '\n';
    report << "Weighted checksum    : " << format_double(output_stats.checksum, 8) << '\n';
    report << "output[CLS,0:8]      : " << preview_floats(output_hidden, 8) << '\n';
}

int main(int argc, char* argv[])
{
    try {
        if (argc > 5) {
            std::cerr << "Usage: " << argv[0]
                      << " [bert_base_top_u280.xclbin] [weights_dir] [output.bin] [device_index]\n";
            return 1;
        }

        const fs::path base_dir = executable_dir(argv[0]);
        const fs::path default_xclbin = base_dir / "bert_base_top.xclbin";
        const fs::path default_weights_dir = base_dir / "weights_exact";
        const fs::path default_output_path = base_dir / "output_hidden_u280.bin";
        const fs::path default_report_path = base_dir / "report_u280.txt";

        const fs::path xclbin_path = (argc >= 2) ? fs::path(argv[1]) : default_xclbin;
        const fs::path weights_dir = (argc >= 3) ? fs::path(argv[2]) : default_weights_dir;
        const fs::path output_path = (argc >= 4) ? fs::path(argv[3]) : default_output_path;
        const fs::path report_path = default_report_path;
        unsigned int device_index = 0;

        if (argc == 5) {
            try {
                std::size_t parsed_chars = 0;
                const unsigned long parsed_value = std::stoul(argv[4], &parsed_chars, 10);
                if (parsed_chars != std::string(argv[4]).size()) {
                    throw std::invalid_argument("trailing characters");
                }
                device_index = static_cast<unsigned int>(parsed_value);
            } catch (const std::exception&) {
                std::cerr << "Invalid device_index: " << argv[4] << '\n';
                std::cerr << "Usage: " << argv[0]
                          << " [bert_base_top_u280.xclbin] [weights_dir] [output.bin] [device_index]\n";
                return 1;
            }
        }

        if (!fs::exists(xclbin_path)) {
            throw std::runtime_error("xclbin not found: " + xclbin_path.string());
        }
        if (!fs::is_directory(weights_dir)) {
            throw std::runtime_error("weights_dir not found: " + weights_dir.string());
        }

        LOG_INFO("U280 standalone host defaults");
        LOG_INFO("xclbin path         = " << fs::absolute(xclbin_path));
        LOG_INFO("weights dir         = " << fs::absolute(weights_dir));
        LOG_INFO("output path         = " << fs::absolute(output_path));
        LOG_INFO("report path         = " << fs::absolute(report_path));
        LOG_INFO("device index        = " << device_index);

        LOG_INFO("Checkpoint 1 - open device " << device_index << " and load xclbin");
        const auto total_start = std::chrono::steady_clock::now();

        xrt::device device(device_index);
        xrt::uuid uuid;
        try {
            uuid = device.load_xclbin(xclbin_path.string());
        } catch (const std::exception& e) {
            LOG_ERROR("Failed to load xclbin '" << fs::absolute(xclbin_path)
                      << "' on device " << device_index << ": " << e.what());
            return 4;
        }
        std::string device_name = "device_index=" + std::to_string(device_index);
        LOG_INFO("Device name: " << device_name);
        LOG_SUCCESS("Checkpoint 1 PASSED");

        LOG_INFO("Checkpoint 2 - instantiate kernel " << KERNEL_NAME);
        xrt::kernel kernel(device, uuid, KERNEL_NAME, true);

        std::array<int, KERNEL_ARG_COUNT> group_ids{};
        for (std::size_t i = 0; i < KERNEL_ARG_COUNT; ++i) {
            group_ids[i] = kernel.group_id(static_cast<int>(i));
            LOG_INFO("kernel.group_id(" << i << ") [" << kArgNames[i] << "] = " << group_ids[i]);
        }
        LOG_SUCCESS("Checkpoint 2 PASSED");

        LOG_INFO("Checkpoint 3 - load runtime inputs and weights from weights_dir");
        const auto file_load_start = std::chrono::steady_clock::now();

        const std::vector<i32> input_ids =
            load_binary_exact<i32>(weights_dir / "input_token_ids_i32.bin", INPUT_COUNT);
        const std::vector<i32> token_type_ids =
            load_binary_exact<i32>(weights_dir / "token_type_ids_i32.bin", INPUT_COUNT);
        const std::vector<i32> attention_mask =
            load_binary_exact<i32>(weights_dir / "attention_mask_i32.bin", INPUT_COUNT);

        const std::vector<float> token_emb =
            load_binary_exact<float>(weights_dir / "word_embeddings.bin", WORD_EMB_FLOAT_COUNT);
        const std::vector<float> pos_emb =
            load_binary_exact<float>(weights_dir / "position_embeddings.bin", POS_EMB_FLOAT_COUNT);
        const std::vector<float> seg_emb =
            load_binary_exact<float>(weights_dir / "token_type_embeddings.bin", SEG_EMB_FLOAT_COUNT);
        const std::vector<float> emb_gamma =
            load_binary_exact<float>(weights_dir / "emb_ln_gamma.bin", HIDDEN_FLOAT_COUNT);
        const std::vector<float> emb_beta =
            load_binary_exact<float>(weights_dir / "emb_ln_beta.bin", HIDDEN_FLOAT_COUNT);

        const std::vector<float> attn_q_w_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_q_weight.bin", ATTN_WEIGHT_FLOAT_COUNT);
        const std::vector<float> attn_q_b_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_q_bias.bin", ATTN_BIAS_FLOAT_COUNT);
        const std::vector<float> attn_k_w_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_k_weight.bin", ATTN_WEIGHT_FLOAT_COUNT);
        const std::vector<float> attn_k_b_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_k_bias.bin", ATTN_BIAS_FLOAT_COUNT);
        const std::vector<float> attn_v_w_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_v_weight.bin", ATTN_WEIGHT_FLOAT_COUNT);
        const std::vector<float> attn_v_b_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_v_bias.bin", ATTN_BIAS_FLOAT_COUNT);
        const std::vector<float> attn_o_w_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_ao_weight.bin", ATTN_WEIGHT_FLOAT_COUNT);
        const std::vector<float> attn_o_b_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_ao_bias.bin", ATTN_BIAS_FLOAT_COUNT);
        const std::vector<float> attn_norm_gamma_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_ln1_gamma.bin", HIDDEN_FLOAT_COUNT);
        const std::vector<float> attn_norm_beta_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_ln1_beta.bin", HIDDEN_FLOAT_COUNT);

        const std::vector<float> ffn_up_w_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_inter_weight.bin", FFN_UP_WEIGHT_FLOAT_COUNT);
        const std::vector<float> ffn_up_b_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_inter_bias.bin", FFN_UP_BIAS_FLOAT_COUNT);
        const std::vector<float> ffn_down_w_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_ffn_weight.bin", FFN_DOWN_WEIGHT_FLOAT_COUNT);
        const std::vector<float> ffn_down_b_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_ffn_bias.bin", FFN_DOWN_BIAS_FLOAT_COUNT);
        const std::vector<float> ffn_norm_gamma_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_ln2_gamma.bin", HIDDEN_FLOAT_COUNT);
        const std::vector<float> ffn_norm_beta_all =
            load_layered_binary_exact<float>(weights_dir, "layer%d_ln2_beta.bin", HIDDEN_FLOAT_COUNT);

        std::vector<float> output_hidden(OUTPUT_FLOAT_COUNT, 0.0f);

        Timings timings;
        timings.file_load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - file_load_start).count();

        const int real_tokens = static_cast<int>(
            std::count_if(attention_mask.begin(), attention_mask.end(), [](i32 v) { return v != 0; }));

        LOG_INFO("Loaded all runtime inputs and weights from: " << fs::absolute(weights_dir));
        LOG_INFO("input_ids[0:8]      = " << preview_integral(input_ids, 8));
        LOG_INFO("real_tokens         = " << real_tokens);
        LOG_INFO("File loading time   = " << format_double(timings.file_load_ms, 3) << " ms");
        LOG_SUCCESS("Checkpoint 3 PASSED");

        std::array<std::size_t, KERNEL_ARG_COUNT> arg_bytes = {
            byte_size(input_ids),
            byte_size(token_type_ids),
            byte_size(attention_mask),
            byte_size(token_emb),
            byte_size(pos_emb),
            byte_size(seg_emb),
            byte_size(emb_gamma),
            byte_size(emb_beta),
            byte_size(attn_q_w_all),
            byte_size(attn_q_b_all),
            byte_size(attn_k_w_all),
            byte_size(attn_k_b_all),
            byte_size(attn_v_w_all),
            byte_size(attn_v_b_all),
            byte_size(attn_o_w_all),
            byte_size(attn_o_b_all),
            byte_size(attn_norm_gamma_all),
            byte_size(attn_norm_beta_all),
            byte_size(ffn_up_w_all),
            byte_size(ffn_up_b_all),
            byte_size(ffn_down_w_all),
            byte_size(ffn_down_b_all),
            byte_size(ffn_norm_gamma_all),
            byte_size(ffn_norm_beta_all),
            byte_size(output_hidden)
        };

        LOG_INFO("Checkpoint 4 - allocate BOs with kernel.group_id(arg_index)");
        const auto bo_alloc_start = std::chrono::steady_clock::now();

        std::array<xrt::bo, KERNEL_ARG_COUNT> bos;
        for (std::size_t i = 0; i < KERNEL_ARG_COUNT; ++i) {
            bos[i] = allocate_arg_bo(device, kernel, static_cast<int>(i), arg_bytes[i]);
        }

        timings.bo_alloc_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bo_alloc_start).count();

        LOG_INFO("BO allocation time  = " << format_double(timings.bo_alloc_ms, 3) << " ms");
        LOG_SUCCESS("Checkpoint 4 PASSED");

        LOG_INFO("Checkpoint 5 - sync all inputs and weights to device");
        const auto h2d_start = std::chrono::steady_clock::now();

        write_bo_from_vector(bos[0], input_ids);
        write_bo_from_vector(bos[1], token_type_ids);
        write_bo_from_vector(bos[2], attention_mask);
        write_bo_from_vector(bos[3], token_emb);
        write_bo_from_vector(bos[4], pos_emb);
        write_bo_from_vector(bos[5], seg_emb);
        write_bo_from_vector(bos[6], emb_gamma);
        write_bo_from_vector(bos[7], emb_beta);
        write_bo_from_vector(bos[8], attn_q_w_all);
        write_bo_from_vector(bos[9], attn_q_b_all);
        write_bo_from_vector(bos[10], attn_k_w_all);
        write_bo_from_vector(bos[11], attn_k_b_all);
        write_bo_from_vector(bos[12], attn_v_w_all);
        write_bo_from_vector(bos[13], attn_v_b_all);
        write_bo_from_vector(bos[14], attn_o_w_all);
        write_bo_from_vector(bos[15], attn_o_b_all);
        write_bo_from_vector(bos[16], attn_norm_gamma_all);
        write_bo_from_vector(bos[17], attn_norm_beta_all);
        write_bo_from_vector(bos[18], ffn_up_w_all);
        write_bo_from_vector(bos[19], ffn_up_b_all);
        write_bo_from_vector(bos[20], ffn_down_w_all);
        write_bo_from_vector(bos[21], ffn_down_b_all);
        write_bo_from_vector(bos[22], ffn_norm_gamma_all);
        write_bo_from_vector(bos[23], ffn_norm_beta_all);

        timings.h2d_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h2d_start).count();

        LOG_INFO("H2D sync time       = " << format_double(timings.h2d_ms, 3) << " ms");
        LOG_SUCCESS("Checkpoint 5 PASSED");

        LOG_INFO("Checkpoint 6 - launch kernel with timeout");
        xrt::run run(kernel);
        for (std::size_t i = 0; i < KERNEL_ARG_COUNT; ++i) {
            run.set_arg(static_cast<int>(i), bos[i]);
        }

        const auto kernel_start = std::chrono::steady_clock::now();
        run.start();
        const ert_cmd_state state = run.wait(KERNEL_TIMEOUT_MS);
        timings.kernel_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - kernel_start).count();

        if (state != ERT_CMD_STATE_COMPLETED) {
            std::ostringstream oss;
            oss << "Kernel did not complete successfully: state=" << state_to_string(state)
                << ", elapsed=" << format_double(timings.kernel_ms, 3) << " ms";
            throw std::runtime_error(oss.str());
        }

        LOG_INFO("Kernel state        = " << state_to_string(state));
        LOG_INFO("Kernel time         = " << format_double(timings.kernel_ms, 3) << " ms");
        LOG_SUCCESS("Checkpoint 6 PASSED");

        LOG_INFO("Checkpoint 7 - sync output back to host");
        const auto d2h_start = std::chrono::steady_clock::now();

        bos[24].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        float* output_ptr = bos[24].map<float*>();
        std::copy(output_ptr, output_ptr + output_hidden.size(), output_hidden.begin());

        timings.d2h_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d2h_start).count();

        LOG_INFO("D2H sync time       = " << format_double(timings.d2h_ms, 3) << " ms");
        LOG_INFO("output[CLS,0:8]     = " << preview_floats(output_hidden, 8));
        LOG_SUCCESS("Checkpoint 7 PASSED");

        LOG_INFO("Checkpoint 8 - save output.bin and report.txt");
        save_binary_exact(output_path, output_hidden);

        const OutputStats output_stats = compute_output_stats(output_hidden);
        timings.total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - total_start).count();

        write_report(report_path,
                     xclbin_path,
                     weights_dir,
                     output_path,
                     hostname_string(),
                     device_name,
                     group_ids,
                     arg_bytes,
                     real_tokens,
                     timings,
                     output_stats,
                     output_hidden);

        LOG_INFO("Output written      = " << fs::absolute(output_path));
        LOG_INFO("Report written      = " << fs::absolute(report_path));
        LOG_SUCCESS("Checkpoint 8 PASSED");

        return 0;
    } catch (const std::bad_alloc& e) {
        LOG_ERROR("Out of memory: " << e.what());
        return 2;
    } catch (const std::exception& e) {
        LOG_ERROR(e.what());
        return 3;
    }
}
