# Gemma 4 (31B, 31B QAT, 26B-A4B) external model extension: dense and
# mixture-of-experts `gemma4` targets, the `gemma4-assistant` MTP drafter and
# the vision sidecar.

find_package(OpenSSL REQUIRED COMPONENTS Crypto)

# Host side: configuration, tokenizer, chat template, tool syntax, draft
# policy, vision prompt and weight maps, artifact probe and registration.
gufo_extension_target(
  NAME gufo_nemotron_e4b
  SOURCES
    chat_template.cpp
    config.cpp
    cycle_trace.cpp
    draft_policy.cpp
    draft_vocab.cpp
    extension.cpp
    nemotron_chat.cpp
    probe.cpp
    text_contract.cpp
    tokenizer.cpp
    tool_syntax.cpp
    e4b/chat_template.cpp
    dflash/weights.cpp
    vision/prompt.cpp
    vision/resize.cpp
    vision/weights.cpp
    weights.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    ICU::uc
    OpenSSL::Crypto
    Threads::Threads
)

if(TARGET gufo_nemotron_e4b)
  target_include_directories(gufo_nemotron_e4b PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  # Registration leaves the provider to gufo_nemotron_e4b_text in HIP builds.
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

# Device side: Gemma's kernels, executor, engine, vision encoder and
# continuation adapter. hip/half_gemm and hip/ggml are excerpts of Gufo
# kernels (each file names its source).
gufo_extension_target(
  NAME gufo_nemotron_e4b_hip
  SOURCES
    continuation_adapter.cpp
    engine.cpp
    hip/device_model.cpp
    hip/executor.cpp
  LINK_LIBRARIES
    gufo_nemotron_e4b
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    roc::hipblas
    OpenSSL::Crypto
    Threads::Threads
)

if(TARGET gufo_nemotron_e4b_hip)
  set(_nemotron_e4b_hip_options -O3 -ffast-math -fno-finite-math-only
    -Wno-unused-command-line-argument)
  gufo_extension_hip_sources(gufo_nemotron_e4b_hip
    SOURCES
      hip/candidates.hip.cpp
      hip/kernels.hip.cpp
      hip/moe_prefill.hip.cpp
      hip/half_gemm.hip.cpp
      vision/encoder.hip
    OPTIONS ${_nemotron_e4b_hip_options}
  )
  # Projections must round identically at every width (verification rows
  # equal single-token decode bit for bit), so they keep strict
  # floating-point semantics. So does prefill attention: under Clang 24, fast
  # math makes a row's result depend on the rest of its forward, and a prefix
  # evaluated with a lookahead then differs from the same prefix on its own.
  gufo_extension_hip_sources(gufo_nemotron_e4b_hip
    SOURCES
      hip/attention_wmma.hip.cpp
      hip/dflash.hip.cpp
      hip/gemv.hip.cpp
      hip/moe.hip.cpp
      hip/wmma_gemv.hip.cpp
    OPTIONS ${_nemotron_e4b_hip_options} -fno-fast-math -ffp-contract=off
  )
  # The GGML-format units keep their upstream options: the configuration's
  # HIP flags without fast math (decode GEMV and the small-batch passes agree
  # bit for bit), the wave64 prefill tiles built for their wave size, and no
  # SLP vectorization in the blocked K-quant prefill tiles, which otherwise
  # spill.
  gufo_extension_hip_sources(gufo_nemotron_e4b_hip
    SOURCES
      hip/ggml/argmax.hip.cpp
      hip/ggml/gemv.hip.cpp
      hip/ggml/gemv_quant.hip.cpp
      hip/ggml/prefill_embed.hip.cpp
  )
  gufo_extension_hip_sources(gufo_nemotron_e4b_hip
    SOURCES
      hip/ggml/prefill_quant_gemm.hip.cpp
    OPTIONS -fno-slp-vectorize
  )
  gufo_extension_hip_sources(gufo_nemotron_e4b_hip
    SOURCES
      hip/ggml/prefill_quant_wave64.hip.cpp
    OPTIONS -mwavefrontsize64 -fno-slp-vectorize
  )
  target_compile_options(gufo_nemotron_e4b_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
  target_include_directories(gufo_nemotron_e4b_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
endif()

# The serving runner, the prompt, chat and bench drivers and the provider
# registration.
gufo_extension_target(
  NAME gufo_nemotron_e4b_text
  SOURCES
    drivers.cpp
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_nemotron_e4b_hip
    gufo_nemotron_e4b
    gufo_ext_runtime
    gufo_ext_hip
)
if(TARGET gufo_nemotron_e4b_text)
  target_compile_options(gufo_nemotron_e4b_text PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

# Nemotron 3.5 Bolt E4B reference contracts. The model itself runs on the
# shared `gemma4` engine above; this target keeps the scalar oracle's tensor
# map and the pinned template tests independent of the serving path.
gufo_extension_target(
  NAME gufo_nemotron_e4b_model
  SOURCES
    e4b/config.cpp
    e4b/weights.cpp
  LINK_LIBRARIES
    gufo_nemotron_e4b
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET gufo_nemotron_e4b_model)
  target_include_directories(gufo_nemotron_e4b_model PUBLIC
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

# Scalar E4B graph oracle: correctness reference for the HIP executor, not
# shipped. It decodes every weight on the fly, so it keeps -O2.
gufo_extension_target(
  NAME gufo_nemotron_e4b_oracle
  SOURCES
    e4b/cpu_forward.cpp
  LINK_LIBRARIES
    gufo_nemotron_e4b_model
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET gufo_nemotron_e4b_oracle)
  target_compile_options(gufo_nemotron_e4b_oracle PRIVATE -O2)
endif()

# CPU reference for the E4B vision tower; the GPU encoder test compares
# against it stage by stage.
gufo_extension_target(
  NAME gufo_nemotron_e4b_vision_reference
  SOURCES vision/reference.cpp
  LINK_LIBRARIES gufo_nemotron_e4b gufo_ext_runtime gufo_ext_core)
if(TARGET gufo_nemotron_e4b_vision_reference)
  target_compile_options(gufo_nemotron_e4b_vision_reference PRIVATE -O2)
endif()

# Tests. Host contracts need no model; the E4B checks read GUFO_GEMMA4_GGUF,
# and the vision checks read GUFO_GEMMA4_MODEL/GUFO_GEMMA4_MMPROJ; they skip
# (77) without them. `nemotron_e4b_tests` builds every test binary, so ctest
# never runs a stale one.
if(BUILD_TESTING AND NOT TARGET nemotron_e4b_tests)
  add_custom_target(nemotron_e4b_tests)
endif()

set(_nemotron_e4b_fixtures "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")

function(_nemotron_e4b_test name labels)
  cmake_parse_arguments(ARG "MODEL" "" "SOURCES;LINK_LIBRARIES" ${ARGN})
  set(target nemotron_e4b_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES ${ARG_SOURCES}
    LINK_LIBRARIES ${ARG_LINK_LIBRARIES} gufo_ext_runtime
  )
  if(NOT TARGET ${target})
    return()
  endif()
  target_compile_definitions(${target} PRIVATE
    GUFO_GEMMA4_FIXTURES="${_nemotron_e4b_fixtures}"
    GUFO_CHAT_TEMPLATE_HF_GOLDENS="${_nemotron_e4b_fixtures}/chat_template_hf_goldens.json")
  add_test(NAME nemotron-e4b.${name} COMMAND ${target})
  set_tests_properties(nemotron-e4b.${name} PROPERTIES
    LABELS "nemotron-e4b;${labels}" SKIP_RETURN_CODE 77)
  if(ARG_MODEL)
    set_tests_properties(nemotron-e4b.${name} PROPERTIES RESOURCE_LOCK nemotron-e4b)
  endif()
  add_dependencies(nemotron_e4b_tests ${target})
endfunction()

_nemotron_e4b_test(config "cpu"
  SOURCES tests/config_test.cpp LINK_LIBRARIES gufo_nemotron_e4b)
_nemotron_e4b_test(tokenizer_contract "cpu;tokenization"
  SOURCES tests/tokenizer_contract_test.cpp LINK_LIBRARIES gufo_nemotron_e4b)
_nemotron_e4b_test(tool_syntax "cpu;tools"
  SOURCES tests/tool_syntax_test.cpp LINK_LIBRARIES gufo_nemotron_e4b)
_nemotron_e4b_test(text_contract "cpu;tools;reasoning;vision"
  SOURCES tests/text_contract_test.cpp LINK_LIBRARIES gufo_nemotron_e4b)

foreach(name IN ITEMS attention_ops kernel_ops projection_ops)
  _nemotron_e4b_test(${name} "hip;gpu;gfx1151"
    SOURCES tests/${name}_test.cpp
    LINK_LIBRARIES gufo_nemotron_e4b_hip gufo_nemotron_e4b gufo_ext_hip)
endforeach()
# Nemotron 3.5 Bolt E4B: the shared Gemma 4 engine owns the model; these
# checks pin its template, reference tensor map and artifact contract.
_nemotron_e4b_test(e4b_chat_template "cpu;gemma4;e4b;chat_template"
  SOURCES e4b/tests/chat_template_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b gufo_nemotron_e4b_model)
if(TARGET nemotron_e4b_e4b_chat_template_test)
  target_compile_definitions(nemotron_e4b_e4b_chat_template_test PRIVATE
    GUFO_GEMMA4_CHAT_GOLDENS="${GUFO_EXTENSION_BUILD_ROOT}/e4b/tests/fixtures/chat_template_goldens.json")
endif()
_nemotron_e4b_test(e4b_tokenizer_goldens "cpu;gemma4;e4b;tokenization;external-model"
  SOURCES tests/e4b_tokenizer_goldens_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b)
if(TARGET nemotron_e4b_e4b_tokenizer_goldens_test)
  target_compile_definitions(nemotron_e4b_e4b_tokenizer_goldens_test PRIVATE
    GUFO_GEMMA4_TOKENIZE_GOLDENS="${GUFO_EXTENSION_BUILD_ROOT}/e4b/tests/fixtures/llama_tokenize_goldens.json")
endif()
_nemotron_e4b_test(e4b_weights "cpu;gemma4;e4b;weights"
  SOURCES e4b/tests/weights_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b_model)
if(TARGET nemotron_e4b_e4b_weights_test)
  target_compile_definitions(nemotron_e4b_e4b_weights_test PRIVATE
    GUFO_GEMMA4_TINY_GGUF="${GUFO_EXTENSION_BUILD_ROOT}/e4b/tests/fixtures/gemma4-tiny-f32.gguf")
endif()
_nemotron_e4b_test(e4b_artifact "cpu;gemma4;e4b;external-model"
  SOURCES e4b/tests/artifact_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b_model)
_nemotron_e4b_test(dflash_weights "cpu;gemma4;e4b;dflash"
  SOURCES tests/dflash_weights_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b)

_nemotron_e4b_test(vision_encoder "hip;gpu;gfx1151;vision;external-model" MODEL
  SOURCES tests/vision_encoder_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b_hip gufo_nemotron_e4b_vision_reference
    gufo_nemotron_e4b gufo_ext_hip)
_nemotron_e4b_test(vision_session "hip;gpu;gfx1151;vision;external-model;slow" MODEL
  SOURCES tests/vision_session_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b_hip gufo_nemotron_e4b gufo_ext_hip)

_nemotron_e4b_test(batched_decode "hip;gpu;gfx1151;gemma4;e4b;external-model;slow" MODEL
  SOURCES tests/batched_decode_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b_hip gufo_nemotron_e4b gufo_ext_hip)

_nemotron_e4b_test(shared_e4b_forward "hip;gpu;gfx1151;gemma4;e4b;external-model;slow" MODEL
  SOURCES tests/shared_e4b_forward_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b_hip gufo_nemotron_e4b_oracle gufo_nemotron_e4b
    gufo_ext_hip)

_nemotron_e4b_test(dflash_forward "hip;gpu;gfx1151;gemma4;e4b;dflash;external-model;slow" MODEL
  SOURCES tests/dflash_forward_test.cpp
  LINK_LIBRARIES gufo_nemotron_e4b_hip gufo_nemotron_e4b gufo_ext_hip)

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/nemotron_e4b)
