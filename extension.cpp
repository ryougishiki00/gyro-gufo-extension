// Host registration for the thin Gyro extension. The text provider itself
// registers from the HIP library (gyro/provider.cpp), because Gufo's
// Flash-Next runner and the trellis kernels are HIP only.
#include <gufo/ext/registry.hpp>

void flash_next_gyro_register(gufo::ext::Registry& registry) {
  (void)registry;
}
