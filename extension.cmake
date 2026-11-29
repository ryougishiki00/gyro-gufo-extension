# Qwen3.8 Flash-Next Gyro-M: a *thin* community extension. Gufo owns the
# Flash-Next runner, executor, tokenizer, vision, cache and MTP drafting. This
# tree contributes only a WeightSource (the Gyro GGUF binding and upload),
# Stages overrides for the routed experts, and the TQ2_T trellis kernels.

gufo_extension_target(
  NAME gufo_flash_next_gyro
  SOURCES
    extension.cpp
    gyro/probe.cpp
    gyro/weights.cpp
    gyro/tq_ref.c
    gyro/tq_codebook.c
  LINK_LIBRARIES
    gufo::qwen38_flash_next
    gufo_ext_core
    gufo_ext_runtime
)

if(TARGET gufo_flash_next_gyro)
  target_include_directories(gufo_flash_next_gyro PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
endif()

if(ENGINE_ENABLE_HIP)
  gufo_extension_target(
    NAME gufo_flash_next_gyro_hip
    SOURCES
      gyro/provider.cpp
      gyro/weight_source.cpp
      gyro/stages.cpp
    LINK_LIBRARIES
      gufo_flash_next_gyro
      gufo::qwen38_flash_next
      gufo::qwen38_flash_next_hip
      gufo::qwen_family
      gufo_ext_core
      gufo_ext_runtime
      gufo_ext_hip
      hip::host
  )

  if(TARGET gufo_flash_next_gyro_hip)
    gufo_extension_hip_sources(gufo_flash_next_gyro_hip
      SOURCES
        gyro/rocm/trellis.hip.cpp
    )
    target_compile_definitions(gufo_flash_next_gyro_hip PRIVATE
      ENGINE_ENABLE_HIP=1)
    target_compile_options(gufo_flash_next_gyro_hip PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O2>
      $<$<COMPILE_LANGUAGE:HIP>:-O3>
      $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>
    )
  endif()

  install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/licenses/gyro.txt"
    DESTINATION share/licenses/gufo/third-party)
endif()

# Host codec contracts: no GPU, no weights.
gufo_extension_target(
  NAME gufo_flash_next_gyro_codec_test
  SOURCES
    tests/codec_test.cpp
  LINK_LIBRARIES
    gufo_flash_next_gyro
    gufo_ext_core
    gufo_ext_runtime
)

if(TARGET gufo_flash_next_gyro_codec_test)
  add_test(NAME flash_next_gyro.codec
    COMMAND gufo_flash_next_gyro_codec_test)
  set_tests_properties(flash_next_gyro.codec PROPERTIES
    LABELS "flash_next_gyro;cpu")
endif()

# Artifact probe and trunk binding against a real Gyro-M GGUF. It reads only
# headers; set FLASH_NEXT_GYRO_MODEL to run it, otherwise it skips.
gufo_extension_target(
  NAME gufo_flash_next_gyro_probe_test
  SOURCES
    tests/probe_test.cpp
  LINK_LIBRARIES
    gufo_flash_next_gyro
    gufo::qwen38_flash_next
    gufo_ext_core
    gufo_ext_runtime
)

if(TARGET gufo_flash_next_gyro_probe_test)
  add_test(NAME flash_next_gyro.probe
    COMMAND gufo_flash_next_gyro_probe_test)
  set_tests_properties(flash_next_gyro.probe PROPERTIES
    LABELS "flash_next_gyro;cpu;external-model"
    SKIP_RETURN_CODE 77)
endif()

# GPU trellis ops against the vendored scalar codec. No model weights.
if(ENGINE_ENABLE_HIP)
  gufo_extension_target(
    NAME gufo_flash_next_gyro_trellis_ops_test
    SOURCES
      tests/trellis_ops_test.cpp
    LINK_LIBRARIES
      gufo_flash_next_gyro
      gufo_flash_next_gyro_hip
      gufo_ext_core
      gufo_ext_runtime
      hip::host
  )

  if(TARGET gufo_flash_next_gyro_trellis_ops_test)
    gufo_extension_hip_sources(gufo_flash_next_gyro_trellis_ops_test
      SOURCES gyro/rocm/trellis.hip.cpp)
    target_compile_definitions(gufo_flash_next_gyro_trellis_ops_test PRIVATE
      ENGINE_ENABLE_HIP=1)
    add_test(NAME flash_next_gyro.trellis_ops
      COMMAND gufo_flash_next_gyro_trellis_ops_test)
    set_tests_properties(flash_next_gyro.trellis_ops PROPERTIES
      LABELS "flash_next_gyro;hip;gpu;gfx1151")
  endif()
endif()
