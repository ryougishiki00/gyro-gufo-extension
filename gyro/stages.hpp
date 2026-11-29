#ifndef GUFO_EXT_FLASH_NEXT_GYRO_STAGES_HPP_
#define GUFO_EXT_FLASH_NEXT_GYRO_STAGES_HPP_

#include <gufo/ext/families/qwen/models/flash_next/stages.hpp>

#include <memory>

namespace gufo::ext::flash_next_gyro {

/// Stages that run the routed TQ2_T experts through the Gyro trellis kernels;
/// every other stage is Gufo's default. Register only the linear hooks: the
/// runner's own MoE passes the routed gate/up pair and down through Linear and
/// LinearGroup, and applies SwiGLU and the epilogue itself.
[[nodiscard]] std::unique_ptr<::gufo::ext::qwen::flash_next::Stages>
CreateGyroStages();

}  // namespace gufo::ext::flash_next_gyro

#endif  // GUFO_EXT_FLASH_NEXT_GYRO_STAGES_HPP_
