/*
 * Gate-P profiling shim wrapping stock libcorrect.so functions to measure
 * exact kernel wall-time share f inside unmodified goestools.
 * Used ONLY during Gate P profiling; never loaded during Gate M A/B timing.
 */

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "correct.h"
#include "correct-sse.h"

extern size_t stock_correct_convolutional_encode(correct_convolutional *conv, const uint8_t *msg,
                                                 size_t msg_len, uint8_t *encoded);
extern ssize_t stock_correct_convolutional_decode(correct_convolutional *conv, const uint8_t *encoded,
                                                  size_t num_encoded_bits, uint8_t *msg);
extern ssize_t stock_correct_convolutional_decode_soft(correct_convolutional *conv,
                                                       const correct_convolutional_soft_t *encoded,
                                                       size_t num_encoded_bits, uint8_t *msg);

extern size_t stock_correct_convolutional_sse_encode(correct_convolutional_sse *conv, const uint8_t *msg,
                                                     size_t msg_len, uint8_t *encoded);
extern ssize_t stock_correct_convolutional_sse_decode(correct_convolutional_sse *conv, const uint8_t *encoded,
                                                      size_t num_encoded_bits, uint8_t *msg);
extern ssize_t stock_correct_convolutional_sse_decode_soft(correct_convolutional_sse *conv,
                                                           const correct_convolutional_soft_t *encoded,
                                                           size_t num_encoded_bits, uint8_t *msg);

extern ssize_t stock_correct_reed_solomon_encode(correct_reed_solomon *rs, const uint8_t *msg,
                                                 size_t msg_length, uint8_t *encoded);
extern ssize_t stock_correct_reed_solomon_decode(correct_reed_solomon *rs, const uint8_t *encoded,
                                                 size_t encoded_length, uint8_t *msg);
extern ssize_t stock_correct_reed_solomon_decode_with_erasures(
    correct_reed_solomon *rs, const uint8_t *encoded, size_t encoded_length,
    const uint8_t *erasure_locations, size_t erasure_length, uint8_t *msg);

static _Atomic uint64_t g_conv_dec_soft_ns = 0, g_conv_dec_soft_calls = 0;
static _Atomic uint64_t g_conv_dec_hard_ns = 0, g_conv_dec_hard_calls = 0;
static _Atomic uint64_t g_conv_enc_ns = 0,      g_conv_enc_calls = 0;
static _Atomic uint64_t g_rs_dec_ns = 0,        g_rs_dec_calls = 0;
static _Atomic uint64_t g_rs_enc_ns = 0,        g_rs_enc_calls = 0;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

const char *libcorrect_demo_variant(void) {
    return "stock-profile";
}

__attribute__((destructor))
static void dump_profile_on_exit(void) {
    const char *path = getenv("LIBCORRECT_PROFILE_OUT");
    if (!path || !path[0]) return;
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    fprintf(fp,
            "{\n"
            "  \"conv_decode_soft_ns\": %llu,\n"
            "  \"conv_decode_soft_calls\": %llu,\n"
            "  \"conv_decode_hard_ns\": %llu,\n"
            "  \"conv_decode_hard_calls\": %llu,\n"
            "  \"conv_encode_ns\": %llu,\n"
            "  \"conv_encode_calls\": %llu,\n"
            "  \"rs_decode_ns\": %llu,\n"
            "  \"rs_decode_calls\": %llu,\n"
            "  \"rs_encode_ns\": %llu,\n"
            "  \"rs_encode_calls\": %llu\n"
            "}\n",
            (unsigned long long)g_conv_dec_soft_ns,
            (unsigned long long)g_conv_dec_soft_calls,
            (unsigned long long)g_conv_dec_hard_ns,
            (unsigned long long)g_conv_dec_hard_calls,
            (unsigned long long)g_conv_enc_ns,
            (unsigned long long)g_conv_enc_calls,
            (unsigned long long)g_rs_dec_ns,
            (unsigned long long)g_rs_dec_calls,
            (unsigned long long)g_rs_enc_ns,
            (unsigned long long)g_rs_enc_calls);
    fclose(fp);
}

size_t correct_convolutional_encode(correct_convolutional *conv, const uint8_t *msg,
                                    size_t msg_len, uint8_t *encoded) {
    uint64_t t0 = now_ns();
    size_t r = stock_correct_convolutional_encode(conv, msg, msg_len, encoded);
    g_conv_enc_ns += now_ns() - t0;
    g_conv_enc_calls += 1;
    return r;
}

ssize_t correct_convolutional_decode(correct_convolutional *conv, const uint8_t *encoded,
                                     size_t num_encoded_bits, uint8_t *msg) {
    uint64_t t0 = now_ns();
    ssize_t r = stock_correct_convolutional_decode(conv, encoded, num_encoded_bits, msg);
    g_conv_dec_hard_ns += now_ns() - t0;
    g_conv_dec_hard_calls += 1;
    return r;
}

ssize_t correct_convolutional_decode_soft(correct_convolutional *conv,
                                          const correct_convolutional_soft_t *encoded,
                                          size_t num_encoded_bits, uint8_t *msg) {
    uint64_t t0 = now_ns();
    ssize_t r = stock_correct_convolutional_decode_soft(conv, encoded, num_encoded_bits, msg);
    g_conv_dec_soft_ns += now_ns() - t0;
    g_conv_dec_soft_calls += 1;
    return r;
}

size_t correct_convolutional_sse_encode(correct_convolutional_sse *conv, const uint8_t *msg,
                                        size_t msg_len, uint8_t *encoded) {
    uint64_t t0 = now_ns();
    size_t r = stock_correct_convolutional_sse_encode(conv, msg, msg_len, encoded);
    g_conv_enc_ns += now_ns() - t0;
    g_conv_enc_calls += 1;
    return r;
}

ssize_t correct_convolutional_sse_decode(correct_convolutional_sse *conv, const uint8_t *encoded,
                                         size_t num_encoded_bits, uint8_t *msg) {
    uint64_t t0 = now_ns();
    ssize_t r = stock_correct_convolutional_sse_decode(conv, encoded, num_encoded_bits, msg);
    g_conv_dec_hard_ns += now_ns() - t0;
    g_conv_dec_hard_calls += 1;
    return r;
}

ssize_t correct_convolutional_sse_decode_soft(correct_convolutional_sse *conv,
                                              const correct_convolutional_soft_t *encoded,
                                              size_t num_encoded_bits, uint8_t *msg) {
    uint64_t t0 = now_ns();
    ssize_t r = stock_correct_convolutional_sse_decode_soft(conv, encoded, num_encoded_bits, msg);
    g_conv_dec_soft_ns += now_ns() - t0;
    g_conv_dec_soft_calls += 1;
    return r;
}

ssize_t correct_reed_solomon_encode(correct_reed_solomon *rs, const uint8_t *msg,
                                    size_t msg_length, uint8_t *encoded) {
    uint64_t t0 = now_ns();
    ssize_t r = stock_correct_reed_solomon_encode(rs, msg, msg_length, encoded);
    g_rs_enc_ns += now_ns() - t0;
    g_rs_enc_calls += 1;
    return r;
}

ssize_t correct_reed_solomon_decode(correct_reed_solomon *rs, const uint8_t *encoded,
                                    size_t encoded_length, uint8_t *msg) {
    uint64_t t0 = now_ns();
    ssize_t r = stock_correct_reed_solomon_decode(rs, encoded, encoded_length, msg);
    g_rs_dec_ns += now_ns() - t0;
    g_rs_dec_calls += 1;
    return r;
}

ssize_t correct_reed_solomon_decode_with_erasures(
    correct_reed_solomon *rs, const uint8_t *encoded, size_t encoded_length,
    const uint8_t *erasure_locations, size_t erasure_length, uint8_t *msg) {
    uint64_t t0 = now_ns();
    ssize_t r = stock_correct_reed_solomon_decode_with_erasures(
        rs, encoded, encoded_length, erasure_locations, erasure_length, msg);
    g_rs_dec_ns += now_ns() - t0;
    g_rs_dec_calls += 1;
    return r;
}
