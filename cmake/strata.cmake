# The files of Strata that the engine uses, with the options that Strata's own build gives them.
set(STRATA_DEFINES STRATA_CUBLASLT_MXFP8=1 STRATA_KV_FP8=1 STRATA_Q4_OPT=1 STRATA_Q6K_EXPERTS=1
                   STRATA_VERIFY_MAX_T=8 STRATA_WITH_LOOP=1)
set(STRATA_SOURCES)
function(strata_files defines options)
  foreach(f ${ARGN})
    set(p ${CMAKE_SOURCE_DIR}/third_party/strata/${f})
    set_source_files_properties(${p} PROPERTIES
      COMPILE_DEFINITIONS "${defines}" COMPILE_OPTIONS "${options}")
    list(APPEND STRATA_SOURCES ${p})
  endforeach()
  set(STRATA_SOURCES ${STRATA_SOURCES} PARENT_SCOPE)
endfunction()

strata_files("STRATA_HAVE_DFLASH2=1" ""
  src/core/device.cu
  src/core/pinned.cu
  src/kernels/cuda/bf16_gemv.cu
  src/kernels/cuda/cvec.cu
  src/kernels/cuda/dense_i8_tc.cu
  src/kernels/cuda/dequant_bf16.cu
  src/kernels/cuda/dflash2.cu
  src/kernels/cuda/elementwise.cu
  src/kernels/cuda/fused_gdn.cu
  src/kernels/cuda/fused_gr.cu
  src/kernels/cuda/gdn.cu
  src/kernels/cuda/gr.cu
  src/kernels/cuda/iq_kernels.cu
  src/kernels/cuda/kv_q4.cu
  src/kernels/cuda/kv_q8.cu
  src/kernels/cuda/kv_stream.cu
  src/kernels/cuda/megakernel_gdn.cu
  src/kernels/cuda/loop_adapter.cu
  src/kernels/cuda/ple.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/qsa_decode_attn.cu
  src/kernels/cuda/qsa_pattn.cu
  src/kernels/cuda/qsa_prompt_attn.cu
  src/kernels/cuda/qsa_select.cu
  src/kernels/cuda/quantize_act.cu
  src/kernels/cuda/rdna_gr.cu
  src/kernels/cuda/rdna_mmvq.cu
  src/kernels/cuda/rope.cu
  src/kernels/cuda/route_prior.cu
  src/kernels/cuda/router_top10.cu
  src/kernels/cuda/s2_expert_grouped.cu
  src/kernels/cuda/s2_gemv_q8.cu
  src/kernels/cuda/s_gemv.cu
  src/kernels/cuda/sampler.cu
  src/kernels/cuda/shared_expert.cu
  src/kernels/cuda/tree_verify_kernels.cu
  src/kernels/cuda/verify_kernels.cu
  src/kernels/cuda/vhead_bitplane.cu
)

strata_files("STRATA_HAVE_DFLASH2=1" ""
  src/core/layout.cpp
  src/core/weights.cpp
  src/kernels/ngram.cpp
  src/ngram/ple_reader.cpp
  src/platform/direct_file.cpp
  src/platform/memory.cpp
)

strata_files("STRATA_HAVE_DFLASH2=1;STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1" ""
  src/core/look.cu
  src/core/remote_expert_opt.cu
)

strata_files("STRATA_HAVE_DFLASH2=1;STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1" ""
  src/core/dflash2.cpp
  src/core/expert_cache.cpp
  src/core/expert_source.cpp
  src/core/layer.cpp
  src/core/mtp.cpp
  src/core/native_dense.cpp
  src/core/native_head.cpp
  src/core/nv_defaults.cpp
  src/core/peer_experts.cpp
  src/core/remote_experts.cpp
  src/core/session.cpp
  src/core/verify.cpp
  src/core/vmm.cpp
)

strata_files("STRATA_HAVE_DFLASH2=1" "--use_fast_math"
  src/kernels/cuda/native_bf16.cu
  src/kernels/cuda/native_flash_attn.cu
  src/kernels/cuda/native_gdn.cu
  src/kernels/cuda/native_gdn_preprocess.cu
  src/kernels/cuda/native_gr_norm.cu
  src/kernels/cuda/native_gr_postops.cu
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/native_moe.cu
  src/kernels/cuda/native_ple_postops.cu
  src/kernels/cuda/native_qsa.cu
  src/kernels/cuda/native_qsa_indexer.cu
  src/kernels/cuda/native_rope.cu
  src/kernels/cuda/native_router.cu
)

strata_files("STRATA_QUANT_X86_TIERS=1;STRATA_SK_X86_TIERS=1" ""
  src/quant/act_ref.cpp
  src/quant/dequant.cpp
  src/quant/dispatch.cpp
  src/quant/dot_generic.cpp
  src/quant/isa.cpp
  src/quant/selfcheck.cpp
  src/quant/types.cpp
)

strata_files("STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1" "/arch:AVX512"
  src/kernels/cpu/expert.cpp
  src/kernels/cpu/iq_avx512.cpp
  src/kernels/cpu/kq_avx512.cpp
  src/kernels/cpu/nvfp4_avx512.cpp
  src/kernels/cpu/tq_avx512.cpp
)

strata_files("" ""
  src/kernels/cuda/nvfp4_decode_sm120_absent.cpp
  src/prefill/dense_fp4_tc_absent.cpp
  src/prefill/mmq_absent.cpp
  src/prefill/moe_fp4_tc_absent.cpp
  src/prefill/moe_fp8_mxf_tc_absent.cpp
)

strata_files("STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1" ""
  src/kernels/cpu/expert_layout.cpp
  src/kernels/cpu/hadamard.cpp
  src/kernels/cpu/native_expert.cpp
  src/kernels/cpu/pool.cpp
  src/kernels/cpu/tq_cpu.cpp
)

strata_files("STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1" "/arch:AVX2"
  src/kernels/cpu/kq_avx2.cpp
  src/kernels/cpu/kq_dots_avx2.cpp
  src/kernels/cpu/nvfp4_avx2.cpp
  src/kernels/cpu/tq_avx2.cpp
)

strata_files("STRATA_HAVE_DFLASH2=1;STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1;STRATA_PREFILL_FUSED=1"
             ""
  src/prefill/gemm.cu
  src/prefill/kernels.cu
)

strata_files("STRATA_HAVE_DFLASH2=1;STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1;STRATA_PREFILL_FUSED=1"
             ""
  src/prefill/prefill.cpp
)

strata_files("" "-Xcompiler=/bigobj;--use_fast_math"
  src/prefill/moe_fused.cu
  src/prefill/moe_fused_iq.cu
  src/prefill/moe_helpers.cu
)

strata_files("STRATA_QUANT_X86_TIERS=1;STRATA_SK_X86_TIERS=1" "/arch:AVX2"
  src/quant/x86/act_avx2.cpp
  src/quant/x86/dot_avx2.cpp
)

strata_files("STRATA_QUANT_X86_TIERS=1;STRATA_SK_X86_TIERS=1" "/arch:AVX"
  src/quant/x86/act_avx.cpp
  src/quant/x86/dot_avx.cpp
)

strata_files("STRATA_QUANT_X86_TIERS=1;STRATA_SK_X86_TIERS=1" "/arch:AVX512"
  src/quant/x86/act_avx512.cpp
  src/quant/x86/dot_avx512.cpp
)

strata_files("STRATA_AVXVNNI=1;STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1" "/arch:AVX2"
  src/kernels/cpu/iq_avx2.cpp
  src/kernels/cpu/q2_avx2.cpp
)

strata_files("STRATA_NATIVE_EXPERTS=1;STRATA_OWN_CPU_QUANT=1" "/arch:AVX"
  src/kernels/cpu/iq_avx1.cpp
  src/kernels/cpu/kq_avx1.cpp
  src/kernels/cpu/q2_avx1.cpp
)
