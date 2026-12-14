/*
 * Differential fuzz target: one of tinymind (C++)'s fuzz harnesses against
 * tinymind-rs, in one libFuzzer binary.
 *
 * TINYMIND_HARNESS names the harness (fuzz_qlstm.cpp, ...), included
 * unmodified from tinymind (C++)'s fuzz/ directory with its entry point
 * renamed. TINYMIND_RS_DIGEST names the matching Rust function from
 * ci/fuzz-diff/src/lib.rs. For each input, the C++ harness runs first (its
 * own property checks still trap), then the Rust layers decode the same
 * bytes, and the two digests of the emitted outputs must be equal: libFuzzer
 * records any input where they are not as a crash.
 *
 * Built by scripts/fuzz-diff.sh with clang++ and -fsanitize=fuzzer,address,
 * undefined, so a sanitizer report means the input left the C++ contract
 * (the Rust wraps or clamps there instead, equivalence rule 9), and a
 * digest mismatch on an input UBSan accepts is a real difference.
 */
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "fuzz_check.hpp"

#define LLVMFuzzerTestOneInput tinymind_cpp_harness
#include TINYMIND_HARNESS
#undef LLVMFuzzerTestOneInput

extern "C" uint64_t TINYMIND_RS_DIGEST(const uint8_t* data, size_t size);

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
    tinymind_fuzz::resetDigest();
    tinymind_cpp_harness(data, size);
    const uint64_t cpp = tinymind_fuzz::digest();
    const uint64_t rust = TINYMIND_RS_DIGEST(data, size);
    if (cpp != rust)
    {
        std::fprintf(stderr,
                     "fuzz-diff: tinymind-rs differs from tinymind (C++) on this input: "
                     "C++ digest %016llx, Rust digest %016llx\n",
                     static_cast<unsigned long long>(cpp),
                     static_cast<unsigned long long>(rust));
        __builtin_trap();
    }
    return 0;
}
