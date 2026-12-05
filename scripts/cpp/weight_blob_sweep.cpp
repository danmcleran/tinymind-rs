// tinymind's weight-blob runtime (cpp/qweightblob.hpp, v21.0): CRC-32,
// checkWeightBlob on valid and damaged blobs, and the field decoders a
// generated bindWeights() calls, on random bytes. tests/weight_blob_sweep.rs
// draws the same blobs and bytes and runs this crate's int8::weight_blob;
// tests/golden/weight_blob/stdout.txt is this program's output.
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "qweightblob.hpp"

static uint32_t gState = 0x5EED0B10u;

static uint32_t next()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

// A draw in [0, n), from the generator's high bits (its low bits cycle).
static uint32_t pick(uint32_t n)
{
    return (next() >> 8) % n;
}

static uint8_t nextByte()
{
    return static_cast<uint8_t>(next() >> 24);
}

static void putLE32(uint8_t* p, uint32_t v)
{
    for (int i = 0; i < 4; ++i)
    {
        p[i] = static_cast<uint8_t>(v >> (8 * i));
    }
}

// A blob as tinymind's weights_blob() writes it: header, then payload.
static std::size_t makeBlob(uint8_t* b, uint32_t layout, const uint8_t* payload, uint32_t n, uint32_t version)
{
    putLE32(b, tinymind::kWeightBlobMagic);
    b[4] = 1;
    b[5] = 0;
    b[6] = 32;
    b[7] = 0;
    putLE32(b + 8, layout);
    putLE32(b + 12, n);
    putLE32(b + 16, tinymind::crc32(payload, n));
    putLE32(b + 20, version);
    putLE32(b + 24, 0);
    putLE32(b + 28, tinymind::crc32(b, 28));
    std::memcpy(b + 32, payload, n);
    return 32u + n;
}

// Rewrite the header CRC, so a changed header field is seen past that check.
static void fixHeaderCrc(uint8_t* b)
{
    putLE32(b + 28, tinymind::crc32(b, 28));
}

int main()
{
    // CRC-32 of random data, whole and in two parts.
    for (int t = 0; t < 40; ++t)
    {
        uint8_t data[80];
        const std::size_t n = pick(81u);
        for (std::size_t i = 0; i < n; ++i)
        {
            data[i] = nextByte();
        }
        const std::size_t cut = n == 0 ? 0 : pick((n + 1u));
        const uint32_t whole = tinymind::crc32(data, n);
        const uint32_t parts = tinymind::crc32Update(tinymind::crc32(data, cut), data + cut, n - cut);
        std::printf("crc n=%zu 0x%08x %s\n", n, static_cast<unsigned>(whole), whole == parts ? "same" : "DIFFERENT");
    }

    // Blobs, valid and damaged: each line gives the damage and the status.
    for (int t = 0; t < 300; ++t)
    {
        uint8_t payload[48];
        const uint32_t n = pick(49u);
        for (uint32_t i = 0; i < n; ++i)
        {
            payload[i] = nextByte();
        }
        const uint32_t layout = next();
        const uint32_t version = next();
        uint8_t blob[96];
        std::size_t size = makeBlob(blob, layout, payload, n, version);
        uint32_t wantLayout = layout;
        uint32_t wantSize = n;
        const uint32_t kind = pick(9u);
        uint32_t detail = 0;
        switch (kind)
        {
        case 0: // intact, maybe with spare bytes after it
            detail = pick(4u);
            for (uint32_t i = 0; i < detail; ++i)
            {
                blob[size++] = nextByte();
            }
            break;
        case 1: // one bit flipped anywhere
            detail = pick(static_cast<uint32_t>(size * 8u));
            blob[detail / 8u] = static_cast<uint8_t>(blob[detail / 8u] ^ (1u << (detail % 8u)));
            break;
        case 2: // cut short
            detail = pick(static_cast<uint32_t>(size));
            size = detail;
            break;
        case 3: // for another architecture
            wantLayout = layout ^ (1u << (pick(32u)));
            break;
        case 4: // the code expects another payload size
            wantSize = n + 1u + pick(8u);
            break;
        case 5: // another format version, header CRC rewritten
            detail = 2u + pick(3u);
            blob[4] = static_cast<uint8_t>(detail);
            fixHeaderCrc(blob);
            break;
        case 6: // another header size, header CRC rewritten
            detail = 16u + pick(32u);
            blob[6] = static_cast<uint8_t>(detail);
            fixHeaderCrc(blob);
            break;
        case 7: // a payload size beyond the bytes, announced and expected
            detail = n + 1u + pick(16u);
            putLE32(blob + 12, detail);
            fixHeaderCrc(blob);
            wantSize = detail;
            break;
        default: // a payload byte changed, its CRC left
            if (n == 0)
            {
                break;
            }
            detail = pick(n);
            blob[32u + detail] = static_cast<uint8_t>(blob[32u + detail] + 1u + pick(255u));
            break;
        }
        tinymind::WeightBlobHeader header = {0, 0, 0, 0};
        const tinymind::WeightBlobStatus status = tinymind::checkWeightBlob(blob, size, wantLayout, wantSize, &header);
        std::printf("blob %d n=%u kind=%u detail=%u: %s", t, static_cast<unsigned>(n), static_cast<unsigned>(kind),
                    static_cast<unsigned>(detail), tinymind::weightBlobStatusName(status));
        if (status == tinymind::WeightBlobStatus::Ok)
        {
            std::printf(" layout=0x%08x size=%u crc=0x%08x version=%u", static_cast<unsigned>(header.layout_hash),
                        static_cast<unsigned>(header.payload_size), static_cast<unsigned>(header.payload_crc),
                        static_cast<unsigned>(header.model_version));
        }
        std::printf("\n");
    }

    // Field decoders on random bytes. Values are drawn near the edges of
    // their ranges so both outcomes show.
    for (int t = 0; t < 200; ++t)
    {
        uint8_t p[36];
        for (uint8_t& b : p)
        {
            b = nextByte();
        }
        // Make some int32s small, so readInt8 and the shift checks pass.
        if (pick(2u))
        {
            putLE32(p, static_cast<uint32_t>(static_cast<int32_t>(pick(400u)) - 200));
        }
        if (pick(2u))
        {
            putLE32(p + 4, static_cast<uint32_t>(static_cast<int32_t>(pick(80u)) - 40));
        }
        if (pick(2u))
        {
            p[3] = static_cast<uint8_t>(p[3] & 0x7Fu);
        }
        if (pick(2u))
        {
            p[15] = static_cast<uint8_t>(p[15] & 0x7Fu);
            putLE32(p + 16, static_cast<uint32_t>(static_cast<int32_t>(pick(80u)) - 40));
        }
        const int32_t lo = static_cast<int32_t>(pick(64u)) - 32;
        const int32_t hi = lo + static_cast<int32_t>(pick(64u));
        int32_t i32v = 0;
        const bool i32ok = tinymind::weight_blob::readInt32(p + 4, lo, hi, i32v);
        int8_t i8v = 0;
        const bool i8ok = tinymind::weight_blob::readInt8(p, i8v);
        float f = 0.0f;
        tinymind::weight_blob::readFloat(p + 8, f);
        uint32_t fbits;
        std::memcpy(&fbits, &f, sizeof(fbits));
        int32_t ints[3];
        tinymind::weight_blob::readInt32s(p + 12, 3, ints);
        tinymind::Requantizer<int32_t, int8_t> rq[2];
        const bool rqok = tinymind::weight_blob::readRequantizers(p, 2, rq);
        std::printf("fields %d: i32[%d,%d] %s %d, i8 %s %d, f32 0x%08x, i32s %d %d %d, rq %s %d %d %d %d %d / %d %d %d %d "
                    "%d\n",
                    t, static_cast<int>(lo), static_cast<int>(hi), i32ok ? "ok" : "out", static_cast<int>(i32v),
                    i8ok ? "ok" : "out", static_cast<int>(i8v), static_cast<unsigned>(fbits), static_cast<int>(ints[0]),
                    static_cast<int>(ints[1]), static_cast<int>(ints[2]), rqok ? "ok" : "out",
                    static_cast<int>(rq[0].multiplier), static_cast<int>(rq[0].shift),
                    static_cast<int>(rq[0].zero_point), static_cast<int>(rq[0].qmin), static_cast<int>(rq[0].qmax),
                    static_cast<int>(rq[1].multiplier), static_cast<int>(rq[1].shift),
                    static_cast<int>(rq[1].zero_point), static_cast<int>(rq[1].qmin), static_cast<int>(rq[1].qmax));
    }

    // readInt16s (v24.0, an SVDF's int16 time weights), appended so the lines
    // above are unchanged: five values from a random odd offset, so both
    // signs and both bytes of every value vary.
    for (int t = 0; t < 40; ++t)
    {
        uint8_t p[16];
        for (uint8_t& b : p)
        {
            b = nextByte();
        }
        const uint32_t at = 1u + 2u * pick(3u);
        int16_t v[5];
        tinymind::weight_blob::readInt16s(p + at, 5, v);
        std::printf("i16s %d at %u: %d %d %d %d %d\n", t, static_cast<unsigned>(at), static_cast<int>(v[0]),
                    static_cast<int>(v[1]), static_cast<int>(v[2]), static_cast<int>(v[3]), static_cast<int>(v[4]));
    }
    return 0;
}
