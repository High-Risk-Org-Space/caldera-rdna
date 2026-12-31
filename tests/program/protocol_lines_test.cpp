// tests/program/protocol_lines_test.cpp - the protocol lines the server reads for the conversation cache and for a
// prompt that does not fit the context or the KV pool (include/basalt/protocol.hpp): their exact form, one line each.
#include "basalt/protocol.hpp"
#include "basalt/program/request_limits.hpp"

#include <cmath>

#include <cstdio>
#include <string>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
static void expect(const std::string& got, const std::string& want, int line) {
    if (got != want) {
        std::printf("FAIL line %d:\n  got  %s  want %s", line, got.c_str(), want.c_str());
        ++g_fail;
    }
}
#define EXPECT(got, want) expect((got), (want), __LINE__)

int main() {
    using namespace basalt::protocol;

    // a park reports the RAM tier's figures
    EXPECT(conversation_line(6, 13314398618ull, 3, 0), "CONV parked=6 bytes=13314398618 evictions=3 refused=0\n");
    EXPECT(conversation_line(0, 0, 0, 942), "CONV parked=0 bytes=0 evictions=0 refused=942\n");
    // a restore adds the tokens it returned and its ms
    EXPECT(conversation_line(5, 12000000000ull, 1, 2, 187342, 912.34), "CONV parked=5 bytes=12000000000 evictions=1 refused=2 restored=187342 restored_ms=912.3\n");
    EXPECT(conversation_line(1, 2, 3, 4, 0, 0.0), "CONV parked=1 bytes=2 evictions=3 refused=4 restored=0 restored_ms=0.0\n");

    // a disk tier adds its own figures, under their own names: a disk write or read is not the RAM tier's
    DiskFigures disk;
    disk.files = 7;
    disk.bytes = 3082856832ull;
    disk.counted = 16647847936ull;
    disk.budget = 68719476736ull;
    disk.written = 11;
    disk.written_bytes = 24117248000ull;
    disk.whole_bytes = 26018865152ull;
    disk.read_bytes = 4692988416ull;
    disk.restored = 9;
    disk.evicted = 2;
    disk.dropped = 1;
    disk.streamed = 6;
    disk.streamed_bytes = 17179869184ull;
    disk.kv_in_files = 5;
    disk.refused_volume = 3;
    EXPECT(conversation_line(1, 2, 3, 4, -1, 0.0, &disk),
           "CONV parked=1 bytes=2 evictions=3 refused=4"
           " disk_files=7 disk_bytes=3082856832 disk_counted=16647847936 disk_budget=68719476736"
           " disk_written=11 disk_written_bytes=24117248000 disk_whole_bytes=26018865152 disk_read_bytes=4692988416"
           " disk_restored=9 disk_evicted=2 disk_dropped=1 disk_streamed=6 disk_streamed_bytes=17179869184"
           " disk_kv_in_files=5 disk_refused_budget=0 disk_refused_volume=3 disk_refused_queue=0\n");
    // ... and the restore's pair still comes after them
    EXPECT(conversation_line(1, 2, 3, 4, 173984, 99.75, &disk),
           "CONV parked=1 bytes=2 evictions=3 refused=4"
           " disk_files=7 disk_bytes=3082856832 disk_counted=16647847936 disk_budget=68719476736"
           " disk_written=11 disk_written_bytes=24117248000 disk_whole_bytes=26018865152 disk_read_bytes=4692988416"
           " disk_restored=9 disk_evicted=2 disk_dropped=1 disk_streamed=6 disk_streamed_bytes=17179869184"
           " disk_kv_in_files=5 disk_refused_budget=0 disk_refused_volume=3 disk_refused_queue=0"
           " restored=173984 restored_ms=99.8\n");

    // the context-overflow ERR: fields for the server, the sentence for people
    EXPECT(context_overflow_line(3000, 500, 3200),
           "ERR context_overflow prompt=3000 max_new=500 context=3200: prompt (3000 tokens) + max_new (500) exceeds the context (3200)\n");
    EXPECT(context_overflow_line(3000, 500, 3200, 2),
           "ERR context_overflow prompt=3000 max_new=500 context=3200 slot=2: prompt (3000 tokens) + max_new (500) exceeds slot 2's context (3200)\n");
    EXPECT(context_no_room_line(4000, 4000),
           "ERR context_no_room prompt=4000 context=4000: prompt (4000 tokens) leaves no room to answer in the context (4000)\n");

    // a prompt the KV pool cannot back: the pool's reason whole, after the sentence the server classifies
    EXPECT(context_kv_room_line(700000, "elastic KV: 700416 cells of KV (+8017 MiB) would take the expert cache below the 452 "
                                        "slots the next prompt chunk needs (9734 now, 112 MiB free above the reserve)"),
           "ERR context_kv_room prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for (elastic KV: "
           "700416 cells of KV (+8017 MiB) would take the expert cache below the 452 slots the next prompt chunk needs (9734 "
           "now, 112 MiB free above the reserve))\n");

    // Request-surface safety caps and strict parsing (phase 4 theme 4): crafted values are refused whole,
    // legitimate ones pass. The caps sit far above the largest legitimate values in the tree (a 248320-entry
    // vocabulary, a 262144-token context, the HTTP layer's 256 MiB body cap).
    {
        using namespace basalt::program;
        CHECK(kMaxVocabEntries == 4194304 && kMaxRequestPayloadBytes == (size_t{256} << 20));
        int32_t i32 = 0;
        int64_t i64 = 0;
        uint64_t u64 = 0;
        float f = 0.0f;
        CHECK(parse_int_strict("20", i32) && i32 == 20);
        CHECK(parse_int_strict("-1", i32) && i32 == -1);
        CHECK(!parse_int_strict("99999999999999999999", i32));   // atoi overflow was UB
        CHECK(!parse_int_strict("20x", i32));
        CHECK(!parse_int_strict("", i32));
        CHECK(!parse_int_strict("+20", i32));
        CHECK(parse_int_strict("9223372036854775807", i64));
        CHECK(!parse_int_strict("9223372036854775808", i64));
        CHECK(parse_int_strict("18446744073709551615", u64));
        CHECK(!parse_int_strict("-1", u64));   // seed must not wrap
        CHECK(parse_float_strict("0.5", f) && f == 0.5f);
        CHECK(parse_float_strict("1e-05", f));
        CHECK(!parse_float_strict("1x", f));   // a partial value was accepted
        CHECK(!parse_float_strict("nan", f));
        CHECK(!parse_float_strict("inf", f));
        CHECK(!parse_float_strict("0x1p3", f));
        int32_t seq[4] = {-1, -1, -1, -1};
        int32_t seq_n = 0;
        CHECK(parse_think_close_seq("10,11,12", seq, seq_n) && seq_n == 3 && seq[2] == 12);
        CHECK(!parse_think_close_seq("10,11,12,13,14", seq, seq_n));
        CHECK(!parse_think_close_seq("10,", seq, seq_n));
        CHECK(!parse_think_close_seq("10,x", seq, seq_n));

        // Sampling validation: every check independent. The crafted request that once passed whole
        // (list filter taken, relax=nan, logprobs=999) is refused; the legitimate form passes.
        SamplingValues v;
        v.tfs = 0.5f;
        v.top_k = 20;
        v.relax = std::nan("");
        v.logprobs = 999;
        CHECK(sampling_range_error(v, true, 4096, 64, 20) != nullptr);
        v.relax = 0.5f;
        CHECK(sampling_range_error(v, true, 4096, 64, 20) != nullptr);   // logprobs still checked
        v.logprobs = 20;
        CHECK(sampling_range_error(v, true, 4096, 64, 20) == nullptr);
        CHECK(sampling_range_error(v, false, 4096, 64, 20) != nullptr);   // more-samplers gate
        SamplingValues plain;
        plain.temperature = 0.7f;
        plain.top_p = 0.95f;
        plain.top_k = 40;
        CHECK(sampling_range_error(plain, false, 4096, 64, 20) == nullptr);
        plain.top_k = -2;
        CHECK(sampling_range_error(plain, false, 4096, 64, 20) != nullptr);
    }

    if (g_fail == 0) std::printf("protocol lines OK\n");
    return g_fail == 0 ? 0 : 1;
}
