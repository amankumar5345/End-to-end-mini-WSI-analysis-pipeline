// wsipipe C++ ONNX Runtime inference app.
//
// Preprocessing intentionally mirrors Python:
//   cv::imread (BGR) -> RGB -> resize INTER_AREA -> float/255
//   -> per-channel (x - mean) / std -> CHW -> NCHW batch 1
//
// Usage:
//   wsipipe_infer --model model.onnx --meta model.json \
//                 --manifest cpp_manifest.csv --out probs.csv [--threads 4]

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Meta {
  int input_size = 224;
  std::vector<float> mean{0.485f, 0.456f, 0.406f};
  std::vector<float> std{0.229f, 0.224f, 0.225f};
};

struct Row {
  std::string path;
  int label = -1;
};

static Meta read_meta(const std::string &path) {
  cv::FileStorage fs(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
  if (!fs.isOpened()) {
    throw std::runtime_error("could not open meta JSON: " + path);
  }
  Meta meta;
  fs["input_size"] >> meta.input_size;
  auto read_seq = [&](const char *name, std::vector<float> &target) {
    cv::FileNode node = fs[name];
    if (node.empty()) return;
    target.clear();
    for (auto it = node.begin(); it != node.end(); ++it) {
      target.push_back(static_cast<float>(*it));
    }
  };
  read_seq("mean", meta.mean);
  read_seq("std", meta.std);
  if (meta.mean.size() != 3 || meta.std.size() != 3) {
    throw std::runtime_error("meta JSON must contain 3 mean and 3 std values");
  }
  return meta;
}

static std::vector<Row> read_manifest(const std::string &path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("could not open manifest: " + path);
  std::vector<Row> rows;
  std::string line;
  bool header = true;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    if (header) {
      header = false;
      continue;
    }
    const auto comma = line.rfind(',');
    Row row;
    if (comma == std::string::npos) {
      row.path = line;
    } else {
      row.path = line.substr(0, comma);
      try {
        row.label = std::stoi(line.substr(comma + 1));
      } catch (...) {
        row.label = -1;
      }
    }
    rows.push_back(row);
  }
  return rows;
}

static std::vector<float> preprocess(const cv::Mat &bgr, const Meta &meta,
                                     const std::string &base_dir) {
  (void)base_dir;
  cv::Mat rgb, resized, f;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  cv::resize(rgb, resized, cv::Size(meta.input_size, meta.input_size), 0, 0, cv::INTER_AREA);
  resized.convertTo(f, CV_32FC3, 1.0 / 255.0);
  const int size = meta.input_size;
  std::vector<float> tensor(static_cast<size_t>(3 * size * size));
  for (int y = 0; y < size; ++y) {
    for (int x = 0; x < size; ++x) {
      const cv::Vec3f px = f.at<cv::Vec3f>(y, x);
      for (int c = 0; c < 3; ++c) {
        tensor[static_cast<size_t>(c * size * size + y * size + x)] =
            (px[c] - meta.mean[c]) / meta.std[c];
      }
    }
  }
  return tensor;
}

int main(int argc, char **argv) {
  std::string model_path, meta_path, manifest_path, out_path;
  int threads = 4;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--model") model_path = next();
    else if (arg == "--meta") meta_path = next();
    else if (arg == "--manifest") manifest_path = next();
    else if (arg == "--out") out_path = next();
    else if (arg == "--threads") threads = std::stoi(next());
    else {
      std::cerr << "unknown argument: " << arg << "\n";
      return 2;
    }
  }
  if (model_path.empty() || meta_path.empty() || manifest_path.empty() || out_path.empty()) {
    std::cerr << "usage: wsipipe_infer --model M --meta META --manifest CSV --out CSV\n";
    return 2;
  }

  const Meta meta = read_meta(meta_path);
  const auto rows = read_manifest(manifest_path);
  if (rows.empty()) {
    std::cerr << "empty manifest\n";
    return 2;
  }

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "wsipipe");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(threads);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef _WIN32
  std::wstring wmodel(model_path.begin(), model_path.end());
  Ort::Session session(env, wmodel.c_str(), options);
#else
  Ort::Session session(env, model_path.c_str(), options);
#endif
  Ort::AllocatorWithDefaultOptions allocator;
  auto input_name_alloc = session.GetInputNameAllocated(0, allocator);
  auto output_name_alloc = session.GetOutputNameAllocated(0, allocator);
  const char *input_names[] = {input_name_alloc.get()};
  const char *output_names[] = {output_name_alloc.get()};

  std::ofstream out(out_path);
  if (!out) throw std::runtime_error("could not write output: " + out_path);
  out << "path,label,prob,latency_ms,total_ms\n";

  std::vector<double> latencies;
  int ok = 0;
  for (const auto &row : rows) {
    const auto t0 = std::chrono::steady_clock::now();
    cv::Mat bgr = cv::imread(row.path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
      std::cerr << "skip unreadable tile: " << row.path << "\n";
      continue;
    }
    auto input = preprocess(bgr, meta, "");
    const int size = meta.input_size;
    std::array<int64_t, 4> shape{1, 3, size, size};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        memory, input.data(), input.size(), shape.data(), shape.size());

    const auto t1 = std::chrono::steady_clock::now();
    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
    const auto t2 = std::chrono::steady_clock::now();

    const float *logits = outputs[0].GetTensorMutableData<float>();
    const float m = std::max(logits[0], logits[1]);
    const double e0 = std::exp(static_cast<double>(logits[0] - m));
    const double e1 = std::exp(static_cast<double>(logits[1] - m));
    const double prob = e1 / (e0 + e1);

    const double latency =
        std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double total = std::chrono::duration<double, std::milli>(t2 - t0).count();
    latencies.push_back(latency);
    out << row.path << "," << row.label << "," << prob << "," << latency << "," << total << "\n";
    ++ok;
  }
  out.close();

  if (latencies.empty()) {
    std::cerr << "no tiles processed\n";
    return 1;
  }
  std::sort(latencies.begin(), latencies.end());
  const double mean =
      std::accumulate(latencies.begin(), latencies.end(), 0.0) / static_cast<double>(latencies.size());
  const double p50 = latencies[latencies.size() / 2];
  const double p95 = latencies[static_cast<size_t>(0.95 * (latencies.size() - 1))];
  std::cout << "tiles=" << ok << " latency_ms_mean=" << mean << " p50=" << p50
            << " p95=" << p95 << " throughput_tiles_s=" << (1000.0 / mean) << "\n";
  return 0;
}
