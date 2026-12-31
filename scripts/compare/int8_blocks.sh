# shellcheck shell=bash
# Sweeps of int8 blocks that turn up in larger models, and of host-side values.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== ssm"
# The state-space layers and builders (cpp/qssm.hpp, buildQSSMParams,
# buildQSelectiveGateParams); tests/ssm_sweep.rs checks the Rust ones against
# the committed golden.
sweep ssm ssm_sweep ssm_sweep -std=c++17 -O3 -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION

echo "== bridge"
# Batch norm (cpp/qbatchnorm.hpp), its builders (buildQBatchNormChannelParams,
# foldBatchNorm) and the int8 <-> Q-format bridges (cpp/qbridge.hpp);
# tests/bridge_sweep.rs checks the Rust ones against the committed golden.
sweep bridge bridge_sweep bridge_sweep -std=c++17 -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION

echo "== host values"
# Real values that do not fit the integer they are converted to, in the host-side
# builders (cpp/include/qcalibration.hpp and beside the layers) and the float
# bridges; tests/host_values_sweep.rs checks the Rust ones against the committed
# golden.
sweep host_values host_values_sweep host_values_sweep -std=c++17 -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION

echo "== stated limits"
# Token ids, shifts and scales outside the ranges the layers document
# (cpp/qembedding.hpp, cpp/qadd.hpp, cpp/qsoftmax_fixedpoint.hpp);
# tests/stated_limits_sweep.rs checks the Rust ones against the committed golden.
sweep stated_limits stated_limits_sweep stated_limits_sweep -std=c++17 -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION

echo "== transformer"
# The transformer building blocks and builders (cpp/qlayernorm.hpp,
# cpp/qembedding.hpp, cpp/qpositional.hpp); tests/transformer_sweep.rs checks
# the Rust ones against the committed golden. -ffp-contract=off: the
# sinusoidal table and the builders are float arithmetic.
sweep transformer transformer_sweep transformer_sweep -std=c++17 -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION

echo "== attention"
# The self-attention layers, KV caches and builders (cpp/qattention1d.hpp,
# cpp/qattention_softmax.hpp, cpp/qcausalattention1d.hpp,
# cpp/qcausalattention_softmax.hpp, cpp/qkvcache.hpp, cpp/qmha.hpp);
# tests/attention_sweep.rs checks the Rust ones against the committed golden.
sweep attention attention_sweep attention_sweep -std=c++17 -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION

echo "== softmax"
# tinymind's QSoftmaxFixedPoint1D over a sweep of calibrations; tests/softmax_sweep.rs
# checks the Rust kernel against the committed golden, so the golden must still be
# what the C++ prints.
sweep softmax softmax_sweep softmax_sweep -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
