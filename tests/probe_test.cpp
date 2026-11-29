// Provider probe and trunk binding against a real Gyro-M artifact. It reads
// GGUF headers only, so it needs no GPU. Set FLASH_NEXT_GYRO_MODEL to run it;
// without the path the test skips (77).
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <optional>
#include <string>

#include "gyro/format.hpp"
#include "gyro/probe.hpp"
#include "gyro/weights.hpp"

namespace {

namespace gyro = gufo::ext::flash_next_gyro;

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

}  // namespace

int main() {
  const char* path = std::getenv("FLASH_NEXT_GYRO_MODEL");
  if (path == nullptr || *path == '\0') {
    std::cerr << "FLASH_NEXT_GYRO_MODEL is not set; skipping\n";
    return 77;
  }
  try {
    std::string error;
    auto reader = gyro::OpenGyroModel(path, &error);
    Require(reader != nullptr, "open: " + error);
    Require(gyro::ProbeFlashNextGyroGguf(*reader),
            "the Gyro provider declined its own artifact");

    gyro::BindState state;
    auto weights = gyro::BindGyroTrunk(*reader, &state, &error);
    Require(weights.has_value(), error);
    Require(!state.rotation.names.empty(),
            "the artifact stores no block-Hadamard rotation");
    Require(weights->layers.size() == weights->config.num_layers,
            "trunk layer count changed");

    std::size_t bound = 0;
    for (const auto& layer : weights->layers) {
      for (const auto* t : {&layer.ffn_gate_exps, &layer.ffn_up_exps,
                            &layer.ffn_down_exps}) {
        Require(!t->empty(), "routed expert tensor is missing");
        const auto* format = gyro::FormatOf(t->format_state);
        Require(format != nullptr, "routed expert has no Gyro format");
        Require(format->signs != nullptr, "rotated expert has no signs");
        Require(format->row_bytes != 0, "rotated expert has no row size");
        Require(gyro::GyroBytes(*t) != 0, " Gyro tensor has no encoded size");
        ++bound;
      }
    }
    std::cout << "PASS: Gyro-M probe and binding: " << bound
              << " trellis expert tensors\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
