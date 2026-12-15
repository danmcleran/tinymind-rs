/*
 * Fuzz harness for tinymind (C++)'s weight blob reader (cpp/qweightblob.hpp),
 * written for tinymind-rs's differential fuzzer in tinymind (C++)'s harness
 * style: scripts/fuzz-diff.sh builds it with diff_main.cpp, and
 * ci/fuzz-diff/src/weight_blob.rs decodes the same bytes through the Rust
 * `int8::weight_blob`. Every output goes to tinymind_fuzz::emit, and the two
 * digests must be equal.
 *
 * A weight blob is what firmware reads from flash or an over-the-air update,
 * so it is the input an attacker controls most directly. Random bytes almost
 * never carry two valid CRC-32s, so a flag byte lets the fuzzer repair the
 * header (magic, version, sizes, layout hash) and either CRC before the
 * check; the CRCs are computed with each library's own crc32, so a CRC
 * difference shows up too.
 *
 * Input, every multi-byte field little-endian:
 *
 *   0      flags: 1 magic, version and header size made valid; 2 the
 *          header's payload size set to the expected one; 4 its layout hash
 *          set to the expected one; 8 payload CRC fixed; 16 header CRC
 *          fixed (last)
 *   1..4   expected layout hash
 *   5..6   expected payload size
 *   7      number of decoder operations, at most 16
 *   8..    the operations, 4 bytes each: kind, offset (2 bytes), count
 *   then   the blob, at most kMaxBlob bytes
 *
 * The decoders read the payload (the blob's bytes after the header) at
 * offsets inside it only: the C++ decoders take a raw pointer and do not
 * check bounds, so a read past the end would leave the C++ contract. The
 * Rust half also calls them out of bounds afterwards, outside the digest.
 *
 * Copyright (c) 2026 Dan McLeran. MIT (see LICENSE).
 */
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fuzz_check.hpp"
#include "qweightblob.hpp"

namespace {

constexpr std::size_t kMaxBlob = 8192;
constexpr std::size_t kMaxOps = 16;

uint32_t le32(const uint8_t* p)
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void put32(uint8_t* p, uint32_t v)
{
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

void emitU8(uint8_t v)
{
    tinymind_fuzz::emitValue(v);
}

void emitU32(uint32_t v)
{
    // Byte by byte, so the digest does not depend on the host's byte order.
    uint8_t b[4];
    put32(b, v);
    tinymind_fuzz::emit(b, 4);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
    using namespace tinymind;
    if (size < 8)
    {
        return 0;
    }
    const uint8_t flags = data[0];
    const uint32_t layoutHash = le32(data + 1);
    const uint32_t payloadSize = static_cast<uint32_t>(data[5]) | (static_cast<uint32_t>(data[6]) << 8);
    std::size_t ops = data[7];
    if (ops > kMaxOps)
    {
        ops = kMaxOps;
    }
    std::size_t at = 8;
    const uint8_t* const opBytes = data + at;
    if (size - at < 4 * ops)
    {
        ops = (size - at) / 4;
    }
    at += 4 * ops;
    std::size_t blobSize = size - at;
    if (blobSize > kMaxBlob)
    {
        blobSize = kMaxBlob;
    }
    static uint8_t blob[kMaxBlob];
    if (blobSize > 0)
    {
        std::memcpy(blob, data + at, blobSize);
    }

    if (blobSize >= kWeightBlobHeaderSize)
    {
        if ((flags & 1u) != 0u)
        {
            put32(blob, kWeightBlobMagic);
            blob[4] = static_cast<uint8_t>(kWeightBlobFormatVersion);
            blob[5] = static_cast<uint8_t>(kWeightBlobFormatVersion >> 8);
            blob[6] = static_cast<uint8_t>(kWeightBlobHeaderSize);
            blob[7] = static_cast<uint8_t>(kWeightBlobHeaderSize >> 8);
        }
        if ((flags & 2u) != 0u)
        {
            put32(blob + 12, payloadSize);
        }
        if ((flags & 4u) != 0u)
        {
            put32(blob + 8, layoutHash);
        }
        if ((flags & 8u) != 0u)
        {
            const std::size_t available = blobSize - kWeightBlobHeaderSize;
            const std::size_t n = payloadSize < available ? payloadSize : available;
            put32(blob + 16, crc32(blob + kWeightBlobHeaderSize, n));
        }
        if ((flags & 16u) != 0u)
        {
            put32(blob + 28, crc32(blob, 28));
        }
    }

    WeightBlobHeader header = {0u, 0u, 0u, 0u};
    const WeightBlobStatus status = checkWeightBlob(blobSize > 0 ? blob : nullptr, blobSize, layoutHash,
                                                    payloadSize, &header);
    emitU8(static_cast<uint8_t>(status));
    if (status == WeightBlobStatus::Ok)
    {
        emitU32(header.layout_hash);
        emitU32(header.payload_size);
        emitU32(header.payload_crc);
        emitU32(header.model_version);
    }

    // The decoders, over whatever follows the header, checked or not.
    const uint8_t* const payload = blob + kWeightBlobHeaderSize;
    const std::size_t payloadBytes = blobSize > kWeightBlobHeaderSize ? blobSize - kWeightBlobHeaderSize : 0u;
    for (std::size_t k = 0; k < ops; ++k)
    {
        const uint8_t* const op = opBytes + 4 * k;
        const uint8_t kind = static_cast<uint8_t>(op[0] % 7u);
        const std::size_t offset = static_cast<std::size_t>(op[1]) | (static_cast<std::size_t>(op[2]) << 8);
        const uint8_t count = op[3];
        // Bytes the operation reads; one that would read past the payload is
        // skipped (marked 0xFF), since the C++ does not check bounds.
        std::size_t width = 0;
        std::size_t n = 0;
        switch (kind)
        {
        case 0: n = count % 17u; width = 4u * n; break;
        case 1: n = count % 17u; width = 2u * n; break;
        case 2: case 3: case 4: width = 4u; break;
        case 5: n = count % 9u; width = 12u * n; break;
        default: n = count; width = n; break;
        }
        if (offset > payloadBytes || payloadBytes - offset < width)
        {
            emitU8(0xFFu);
            continue;
        }
        emitU8(kind);
        const uint8_t* const p = payload + offset;
        switch (kind)
        {
        case 0:
        {
            int32_t out[16];
            weight_blob::readInt32s(p, n, out);
            for (std::size_t i = 0; i < n; ++i)
            {
                emitU32(static_cast<uint32_t>(out[i]));
            }
            break;
        }
        case 1:
        {
            int16_t out[16];
            weight_blob::readInt16s(p, n, out);
            for (std::size_t i = 0; i < n; ++i)
            {
                emitU32(static_cast<uint32_t>(static_cast<int32_t>(out[i])));
            }
            break;
        }
        case 2:
        {
            // Bounds from the count byte: [-(2^(c % 32)), 2^(c % 31) - 1].
            const int64_t lo = -(int64_t(1) << (count % 32u));
            const int64_t hi = (int64_t(1) << (count % 31u)) - 1;
            int32_t out = 0;
            const bool ok = weight_blob::readInt32(p, static_cast<int32_t>(lo), static_cast<int32_t>(hi), out);
            emitU8(ok ? 1u : 0u);
            if (ok)
            {
                emitU32(static_cast<uint32_t>(out));
            }
            break;
        }
        case 3:
        {
            int8_t out = 0;
            const bool ok = weight_blob::readInt8(p, out);
            emitU8(ok ? 1u : 0u);
            if (ok)
            {
                emitU8(static_cast<uint8_t>(out));
            }
            break;
        }
        case 4:
        {
            float out = 0.0f;
            weight_blob::readFloat(p, out);
            uint32_t bits = 0;
            std::memcpy(&bits, &out, 4);
            emitU32(bits);
            break;
        }
        case 5:
        {
            Requantizer<int32_t, int8_t> out[8];
            const bool ok = weight_blob::readRequantizers(p, n, out);
            emitU8(ok ? 1u : 0u);
            for (std::size_t i = 0; i < n; ++i)
            {
                emitU32(static_cast<uint32_t>(out[i].multiplier));
                emitU32(static_cast<uint32_t>(out[i].shift));
                emitU8(static_cast<uint8_t>(out[i].zero_point));
                emitU8(static_cast<uint8_t>(out[i].qmin));
                emitU8(static_cast<uint8_t>(out[i].qmax));
            }
            break;
        }
        default:
        {
            // A CRC continued from a seed made of the offset.
            const uint32_t seed = static_cast<uint32_t>(offset) * 0x9E3779B1u;
            emitU32(crc32Update(seed, p, n));
            break;
        }
        }
    }
    return 0;
}
