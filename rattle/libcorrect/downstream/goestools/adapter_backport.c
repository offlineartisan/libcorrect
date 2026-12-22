/*
 * Arm B2 (Pure-Rust Backport, zero Rattle dep) adapter for libcorrect.so.
 *
 * Wraps unmodified upstream libcorrect objects with runtime AVX2 dispatch
 * (`lc_bp_has_avx2()` via Rust `is_x86_feature_detected!("avx2")`) and
 * stock fallback for non-AVX2 CPUs or unsupported parameters.
 */

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "correct.h"
#include "correct-sse.h"

/* Stock renamed entry points for non-AVX2 fallback */
extern correct_convolutional *stock_correct_convolutional_create(
    size_t inv_rate, size_t order, const correct_convolutional_polynomial_t *poly);
extern void stock_correct_convolutional_destroy(correct_convolutional *conv);
extern size_t stock_correct_convolutional_encode_len(correct_convolutional *conv, size_t msg_len);
extern size_t stock_correct_convolutional_encode(correct_convolutional *conv, const uint8_t *msg,
                                                 size_t msg_len, uint8_t *encoded);
extern ssize_t stock_correct_convolutional_decode(correct_convolutional *conv, const uint8_t *encoded,
                                                  size_t num_encoded_bits, uint8_t *msg);
extern ssize_t stock_correct_convolutional_decode_soft(correct_convolutional *conv,
                                                       const correct_convolutional_soft_t *encoded,
                                                       size_t num_encoded_bits, uint8_t *msg);

extern correct_convolutional_sse *stock_correct_convolutional_sse_create(
    size_t rate, size_t order, const correct_convolutional_polynomial_t *poly);
extern void stock_correct_convolutional_sse_destroy(correct_convolutional_sse *conv);
extern size_t stock_correct_convolutional_sse_encode_len(correct_convolutional_sse *conv, size_t msg_len);
extern size_t stock_correct_convolutional_sse_encode(correct_convolutional_sse *conv, const uint8_t *msg,
                                                     size_t msg_len, uint8_t *encoded);
extern ssize_t stock_correct_convolutional_sse_decode(correct_convolutional_sse *conv, const uint8_t *encoded,
                                                      size_t num_encoded_bits, uint8_t *msg);
extern ssize_t stock_correct_convolutional_sse_decode_soft(correct_convolutional_sse *conv,
                                                           const correct_convolutional_soft_t *encoded,
                                                           size_t num_encoded_bits, uint8_t *msg);

extern correct_reed_solomon *stock_correct_reed_solomon_create(
    uint16_t primitive_polynomial, uint8_t first_consecutive_root,
    uint8_t generator_root_gap, size_t num_roots);
extern void stock_correct_reed_solomon_destroy(correct_reed_solomon *rs);
extern ssize_t stock_correct_reed_solomon_encode(correct_reed_solomon *rs, const uint8_t *msg,
                                                 size_t msg_length, uint8_t *encoded);
extern ssize_t stock_correct_reed_solomon_decode(correct_reed_solomon *rs, const uint8_t *encoded,
                                                 size_t encoded_length, uint8_t *msg);
extern ssize_t stock_correct_reed_solomon_decode_with_erasures(
    correct_reed_solomon *rs, const uint8_t *encoded, size_t encoded_length,
    const uint8_t *erasure_locations, size_t erasure_length, uint8_t *msg);

/* Pure-Rust backport FFI */
typedef struct lc_bp_conv lc_bp_conv;
typedef struct lc_bp_rs lc_bp_rs;

extern int lc_bp_has_avx2(void);
extern lc_bp_conv *lc_bp_conv_create(size_t inv_rate, size_t order, const uint16_t *poly);
extern void lc_bp_conv_destroy(lc_bp_conv *conv);
extern size_t lc_bp_conv_encode_len(const lc_bp_conv *conv, size_t msg_len);
extern size_t lc_bp_conv_encode(const lc_bp_conv *conv, const uint8_t *msg, size_t msg_len, uint8_t *encoded);
extern ssize_t lc_bp_conv_decode(lc_bp_conv *conv, const uint8_t *encoded, size_t num_encoded_bits, uint8_t *msg);
extern ssize_t lc_bp_conv_decode_soft(lc_bp_conv *conv, const uint8_t *soft, size_t num_encoded_bits, uint8_t *msg);

extern lc_bp_rs *lc_bp_rs_create(uint16_t primitive_polynomial, uint8_t first_consecutive_root,
                                 uint8_t generator_root_gap, size_t num_roots);
extern void lc_bp_rs_destroy(lc_bp_rs *rs);
extern ssize_t lc_bp_rs_encode(lc_bp_rs *rs, const uint8_t *msg, size_t msg_len, uint8_t *encoded);
extern ssize_t lc_bp_rs_decode(lc_bp_rs *rs, const uint8_t *encoded, size_t encoded_len, uint8_t *msg);
extern ssize_t lc_bp_rs_decode_with_erasures(lc_bp_rs *rs, const uint8_t *encoded, size_t encoded_len,
                                             const uint8_t *erasures, size_t erasure_len, uint8_t *msg);

const char *libcorrect_demo_variant(void) {
    return "backport";
}

/* Lightweight handle-to-sidecar registry (thread-safe, O(1) typical) */
#define MAX_SLOTS 256
typedef struct {
    void *key;
    void *val;
} slot_t;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static slot_t g_slots[MAX_SLOTS];

static void slot_put(void *key, void *val) {
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < MAX_SLOTS; i++) {
        if (g_slots[i].key == NULL || g_slots[i].key == key) {
            g_slots[i].key = key;
            g_slots[i].val = val;
            pthread_mutex_unlock(&g_mu);
            return;
        }
    }
    pthread_mutex_unlock(&g_mu);
}

static void *slot_get(const void *key) {
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < MAX_SLOTS; i++) {
        if (g_slots[i].key == key) {
            void *v = g_slots[i].val;
            pthread_mutex_unlock(&g_mu);
            return v;
        }
    }
    pthread_mutex_unlock(&g_mu);
    return NULL;
}

static void *slot_take(const void *key) {
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < MAX_SLOTS; i++) {
        if (g_slots[i].key == key) {
            void *v = g_slots[i].val;
            g_slots[i].key = NULL;
            g_slots[i].val = NULL;
            pthread_mutex_unlock(&g_mu);
            return v;
        }
    }
    pthread_mutex_unlock(&g_mu);
    return NULL;
}

static inline bool use_backport(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        cached = lc_bp_has_avx2();
    }
    return cached != 0;
}

/* ---- Convolutional (portable) ---- */

correct_convolutional *correct_convolutional_create(
    size_t inv_rate, size_t order, const correct_convolutional_polynomial_t *poly) {
    correct_convolutional *c = stock_correct_convolutional_create(inv_rate, order, poly);
    if (c && use_backport() && (inv_rate == 2 || inv_rate == 3) && order >= 5 && order <= 12) {
        lc_bp_conv *bp = lc_bp_conv_create(inv_rate, order, poly);
        if (bp) slot_put(c, bp);
    }
    return c;
}

void correct_convolutional_destroy(correct_convolutional *conv) {
    lc_bp_conv *bp = (lc_bp_conv *)slot_take(conv);
    if (bp) lc_bp_conv_destroy(bp);
    stock_correct_convolutional_destroy(conv);
}

size_t correct_convolutional_encode(correct_convolutional *conv, const uint8_t *msg,
                                    size_t msg_len, uint8_t *encoded) {
    lc_bp_conv *bp = (lc_bp_conv *)slot_get(conv);
    if (bp) return lc_bp_conv_encode(bp, msg, msg_len, encoded);
    return stock_correct_convolutional_encode(conv, msg, msg_len, encoded);
}

ssize_t correct_convolutional_decode(correct_convolutional *conv, const uint8_t *encoded,
                                     size_t num_encoded_bits, uint8_t *msg) {
    lc_bp_conv *bp = (lc_bp_conv *)slot_get(conv);
    if (bp) return lc_bp_conv_decode(bp, encoded, num_encoded_bits, msg);
    return stock_correct_convolutional_decode(conv, encoded, num_encoded_bits, msg);
}

ssize_t correct_convolutional_decode_soft(correct_convolutional *conv,
                                          const correct_convolutional_soft_t *encoded,
                                          size_t num_encoded_bits, uint8_t *msg) {
    lc_bp_conv *bp = (lc_bp_conv *)slot_get(conv);
    if (bp) return lc_bp_conv_decode_soft(bp, encoded, num_encoded_bits, msg);
    return stock_correct_convolutional_decode_soft(conv, encoded, num_encoded_bits, msg);
}

/* ---- Convolutional (SSE) ---- */

correct_convolutional_sse *correct_convolutional_sse_create(
    size_t rate, size_t order, const correct_convolutional_polynomial_t *poly) {
    correct_convolutional_sse *c = stock_correct_convolutional_sse_create(rate, order, poly);
    if (c && use_backport() && (rate == 2 || rate == 3) && order >= 5 && order <= 12) {
        lc_bp_conv *bp = lc_bp_conv_create(rate, order, poly);
        if (bp) slot_put(c, bp);
    }
    return c;
}

void correct_convolutional_sse_destroy(correct_convolutional_sse *conv) {
    lc_bp_conv *bp = (lc_bp_conv *)slot_take(conv);
    if (bp) lc_bp_conv_destroy(bp);
    stock_correct_convolutional_sse_destroy(conv);
}

size_t correct_convolutional_sse_encode(correct_convolutional_sse *conv, const uint8_t *msg,
                                        size_t msg_len, uint8_t *encoded) {
    lc_bp_conv *bp = (lc_bp_conv *)slot_get(conv);
    if (bp) return lc_bp_conv_encode(bp, msg, msg_len, encoded);
    return stock_correct_convolutional_sse_encode(conv, msg, msg_len, encoded);
}

ssize_t correct_convolutional_sse_decode(correct_convolutional_sse *conv, const uint8_t *encoded,
                                         size_t num_encoded_bits, uint8_t *msg) {
    lc_bp_conv *bp = (lc_bp_conv *)slot_get(conv);
    if (bp) return lc_bp_conv_decode(bp, encoded, num_encoded_bits, msg);
    return stock_correct_convolutional_sse_decode(conv, encoded, num_encoded_bits, msg);
}

ssize_t correct_convolutional_sse_decode_soft(correct_convolutional_sse *conv,
                                              const correct_convolutional_soft_t *encoded,
                                              size_t num_encoded_bits, uint8_t *msg) {
    lc_bp_conv *bp = (lc_bp_conv *)slot_get(conv);
    if (bp) return lc_bp_conv_decode_soft(bp, encoded, num_encoded_bits, msg);
    return stock_correct_convolutional_sse_decode_soft(conv, encoded, num_encoded_bits, msg);
}

/* ---- Reed-Solomon ---- */

correct_reed_solomon *correct_reed_solomon_create(
    uint16_t primitive_polynomial, uint8_t first_consecutive_root,
    uint8_t generator_root_gap, size_t num_roots) {
    correct_reed_solomon *rs = stock_correct_reed_solomon_create(
        primitive_polynomial, first_consecutive_root, generator_root_gap, num_roots);
    if (rs && use_backport() && (num_roots == 16 || num_roots == 32)) {
        lc_bp_rs *bp = lc_bp_rs_create(
            primitive_polynomial, first_consecutive_root, generator_root_gap, num_roots);
        if (bp) slot_put(rs, bp);
    }
    return rs;
}

void correct_reed_solomon_destroy(correct_reed_solomon *rs) {
    lc_bp_rs *bp = (lc_bp_rs *)slot_take(rs);
    if (bp) lc_bp_rs_destroy(bp);
    stock_correct_reed_solomon_destroy(rs);
}

ssize_t correct_reed_solomon_encode(correct_reed_solomon *rs, const uint8_t *msg,
                                    size_t msg_length, uint8_t *encoded) {
    lc_bp_rs *bp = (lc_bp_rs *)slot_get(rs);
    if (bp) return lc_bp_rs_encode(bp, msg, msg_length, encoded);
    return stock_correct_reed_solomon_encode(rs, msg, msg_length, encoded);
}

ssize_t correct_reed_solomon_decode(correct_reed_solomon *rs, const uint8_t *encoded,
                                    size_t encoded_length, uint8_t *msg) {
    lc_bp_rs *bp = (lc_bp_rs *)slot_get(rs);
    if (bp) return lc_bp_rs_decode(bp, encoded, encoded_length, msg);
    return stock_correct_reed_solomon_decode(rs, encoded, encoded_length, msg);
}

ssize_t correct_reed_solomon_decode_with_erasures(
    correct_reed_solomon *rs, const uint8_t *encoded, size_t encoded_length,
    const uint8_t *erasure_locations, size_t erasure_length, uint8_t *msg) {
    lc_bp_rs *bp = (lc_bp_rs *)slot_get(rs);
    if (bp) return lc_bp_rs_decode_with_erasures(
        bp, encoded, encoded_length, erasure_locations, erasure_length, msg);
    return stock_correct_reed_solomon_decode_with_erasures(
        rs, encoded, encoded_length, erasure_locations, erasure_length, msg);
}
