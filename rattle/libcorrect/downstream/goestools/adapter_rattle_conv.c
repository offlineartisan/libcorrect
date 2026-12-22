/*
 * Arm B1 (Proved Rattle Opt) Convolutional adapter for libcorrect.so.
 *
 * Dispatches hot Convolutional (Viterbi soft/hard decode + encode) paths to
 * the formally proved 0-axiom AVX2 kernels in `liblibcorrect_rattle.so`.
 * Runtime CPU dispatch via `__builtin_cpu_supports("avx2")` with automatic
 * fallback to stock upstream C.
 */

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "correct.h"
#include "correct-sse.h"
#include "correct/convolutional/convolutional.h"
#include "correct/convolutional/sse/convolutional.h"

/* ---- Proved Rattle Opt C ABI (`liblibcorrect_rattle.so`) ---- */
extern size_t libcorrect_rattle_conv_encode_bits_opt(
    const uint8_t *msg_ptr, size_t msg_len,
    const uint8_t *rev_table_ptr, size_t rev_table_len,
    size_t rate, size_t order,
    uint8_t *encoded_ptr, size_t encoded_len);

extern void libcorrect_rattle_viterbi_inner_k7_soft_opt(
    const uint8_t *soft_ptr, size_t soft_len,
    const uint8_t *sym_b_ptr, size_t sym_b_len,
    uint16_t *errors_ptr, size_t errors_len,
    uint8_t *history_ptr, size_t history_len,
    size_t rate, size_t hist_index, size_t cap, size_t steps);

extern void libcorrect_rattle_viterbi_inner_k7_hard_opt(
    const uint8_t *hard_syms_ptr, size_t hard_syms_len,
    const uint8_t *sym_u8_ptr, size_t sym_u8_len,
    uint16_t *errors_ptr, size_t errors_len,
    uint8_t *history_ptr, size_t history_len,
    size_t rate, size_t hist_index, size_t cap, size_t steps);

extern uint8_t libcorrect_rattle_viterbi_inner_k9_soft_r2_opt(
    const uint8_t *soft_ptr, size_t soft_len,
    const uint8_t *sym_b_ptr, size_t sym_b_len,
    uint16_t *errors_a_ptr, size_t errors_a_len,
    uint16_t *errors_b_ptr, size_t errors_b_len,
    uint8_t *history_ptr, size_t history_len,
    size_t hist_index, size_t cap, size_t steps, uint8_t read_is_a_in);

extern uint8_t libcorrect_rattle_viterbi_inner_block_soft_opt(
    const uint8_t *soft_ptr, size_t soft_len, size_t rate,
    const uint8_t *low_sym_ptr, size_t low_sym_len,
    const uint8_t *high_sym_ptr, size_t high_sym_len,
    uint16_t *errors_a_ptr, size_t errors_a_len,
    uint16_t *errors_b_ptr, size_t errors_b_len,
    uint8_t *history_ptr, size_t history_len,
    size_t highbit, size_t hist_index, size_t cap, size_t steps,
    uint8_t read_is_a_in);

extern uint8_t libcorrect_rattle_viterbi_inner_block_hard_opt(
    const uint8_t *hard_syms_ptr, size_t hard_syms_len, size_t rate,
    const uint8_t *low_sym_ptr, size_t low_sym_len,
    const uint8_t *high_sym_ptr, size_t high_sym_len,
    uint16_t *errors_a_ptr, size_t errors_a_len,
    uint16_t *errors_b_ptr, size_t errors_b_len,
    uint8_t *history_ptr, size_t history_len,
    size_t highbit, size_t hist_index, size_t cap, size_t steps,
    uint8_t read_is_a_in);

extern size_t libcorrect_rattle_viterbi_search_and_renorm_opt(
    uint16_t *distances_ptr, size_t distances_len, size_t n, uint8_t do_renorm);

/* ---- Stock renamed entry points for fallback ---- */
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

const char *libcorrect_demo_variant(void) {
    return "rattle";
}

static inline bool has_avx2(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        __builtin_cpu_init();
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    }
    return cached != 0;
}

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

typedef struct {
    size_t rate;
    size_t order;
    size_t numstates;
    size_t highbit;
    uint8_t *rev_table;
    uint8_t *low_sym;
    uint8_t *high_sym;
    uint8_t *sym_u8;
    uint8_t *sym_b;
    uint8_t *hist_flat;
    size_t hist_flat_cap;
    uint8_t *hard_syms;
    size_t hard_syms_cap;
} rattle_conv_t;

static rattle_conv_t *rattle_conv_create(const correct_convolutional *conv) {
    rattle_conv_t *rc = (rattle_conv_t *)calloc(1, sizeof(rattle_conv_t));
    if (!rc) return NULL;
    rc->rate = conv->rate;
    rc->order = conv->order;
    rc->numstates = conv->numstates;
    rc->highbit = (size_t)1 << (conv->order - 1);

    rc->rev_table = (uint8_t *)malloc(rc->numstates);
    rc->low_sym = (uint8_t *)malloc(rc->highbit);
    rc->high_sym = (uint8_t *)malloc(rc->highbit);
    rc->sym_u8 = (uint8_t *)malloc(2 * rc->highbit);
    rc->sym_b = (uint8_t *)malloc(4 * rc->highbit);
    if (!rc->rev_table || !rc->low_sym || !rc->high_sym || !rc->sym_u8 || !rc->sym_b) {
        free(rc->rev_table);
        free(rc->low_sym);
        free(rc->high_sym);
        free(rc->sym_u8);
        free(rc->sym_b);
        free(rc);
        return NULL;
    }

    for (size_t i = 0; i < rc->numstates; i++) {
        unsigned int out = conv->table[i];
        uint8_t rev = 0;
        for (size_t r = 0; r < rc->rate; r++) {
            rev = (uint8_t)((rev << 1) | ((out >> r) & 1u));
        }
        rc->rev_table[i] = rev;
    }
    for (size_t s = 0; s < rc->highbit; s++) {
        uint8_t lo = (uint8_t)conv->table[s];
        uint8_t hi = (uint8_t)conv->table[rc->highbit + s];
        rc->low_sym[s] = lo;
        rc->high_sym[s] = hi;
        rc->sym_u8[s] = lo;
        rc->sym_u8[rc->highbit + s] = hi;
        rc->sym_b[2 * s] = (uint8_t)(2 * lo);
        rc->sym_b[2 * s + 1] = (uint8_t)(2 * lo + 1);
        rc->sym_b[2 * rc->highbit + 2 * s] = (uint8_t)(2 * hi);
        rc->sym_b[2 * rc->highbit + 2 * s + 1] = (uint8_t)(2 * hi + 1);
    }
    return rc;
}

static void rattle_conv_destroy(correct_convolutional *conv, rattle_conv_t *rc) {
    if (!rc) return;
    if (rc->hist_flat && conv && conv->history_buffer) {
        conv->history_buffer->history[0] = rc->hist_flat;
        for (unsigned int i = 1; i < conv->history_buffer->cap; i++) {
            conv->history_buffer->history[i] = NULL;
        }
        rc->hist_flat = NULL;
    }
    free(rc->hist_flat);
    free(rc->hard_syms);
    free(rc->rev_table);
    free(rc->low_sym);
    free(rc->high_sym);
    free(rc->sym_u8);
    free(rc->sym_b);
    free(rc);
}

static bool rattle_conv_ensure_flat_history(correct_convolutional *conv, rattle_conv_t *rc) {
    history_buffer *hb = conv->history_buffer;
    if (rc->hist_flat && rc->hist_flat_cap == hb->cap) {
        return true;
    }
    size_t total = (size_t)hb->cap * rc->highbit;
    uint8_t *flat = (uint8_t *)calloc(total, 1);
    if (!flat) return false;
    for (unsigned int i = 0; i < hb->cap; i++) {
        free(hb->history[i]);
        hb->history[i] = flat + (size_t)i * rc->highbit;
    }
    rc->hist_flat = flat;
    rc->hist_flat_cap = hb->cap;
    return true;
}

static size_t rattle_conv_encode_impl(correct_convolutional *conv, rattle_conv_t *rc,
                                      const uint8_t *msg, size_t msg_len, uint8_t *encoded) {
    size_t enc_bits = conv->rate * (8 * msg_len + conv->order + 1);
    size_t enc_bytes = (enc_bits + 7) / 8;
    return libcorrect_rattle_conv_encode_bits_opt(
        msg, msg_len, rc->rev_table, rc->numstates,
        rc->rate, rc->order, encoded, enc_bytes);
}

static ssize_t rattle_conv_decode_impl(correct_convolutional *conv, rattle_conv_t *rc,
                                       const uint8_t *hard_encoded,
                                       const correct_convolutional_soft_t *soft_encoded,
                                       size_t num_encoded_bits, uint8_t *msg,
                                       bool is_sse) {
    if (num_encoded_bits % conv->rate) {
        return -1;
    }
    size_t sets = num_encoded_bits / conv->rate;
    size_t num_encoded_bytes = (num_encoded_bits + 7) / 8;

    if (!conv->has_init_decode) {
        uint64_t max_error_per_input = (uint64_t)conv->rate * 255ULL;
        unsigned int renorm_iv = (unsigned int)((is_sse ? (65535ULL / 2ULL) : 65535ULL) / max_error_per_input);
        unsigned int tb_len = is_sse ? (100u * (unsigned int)conv->order) : (15u * (unsigned int)conv->order);
        _convolutional_decode_init(conv, 5u * (unsigned int)conv->order, tb_len, renorm_iv);
    }

    if (!rattle_conv_ensure_flat_history(conv, rc)) {
        return -1;
    }

    if (!soft_encoded) {
        bit_reader_reconfigure(conv->bit_reader, hard_encoded, num_encoded_bytes);
    }
    bit_writer_reconfigure(conv->bit_writer, msg, num_encoded_bytes);
    error_buffer_reset(conv->errors);
    history_buffer_reset(conv->history_buffer);

    convolutional_decode_warmup(conv, (unsigned int)sets, soft_encoded);

    size_t inner_start = conv->order - 1;
    size_t inner_end = sets - conv->order + 1;
    if (inner_end > inner_start) {
        size_t inner_steps = inner_end - inner_start;
        history_buffer *hb = conv->history_buffer;
        size_t cap = hb->cap;
        size_t renorm_iv = hb->renormalize_interval;
        size_t min_tb = hb->min_traceback_length;
        size_t hist_total = cap * rc->highbit;
        uint16_t *errors_a = conv->errors->errors[0];
        uint16_t *errors_b = conv->errors->errors[1];
        bool read_is_a = (conv->errors->read_errors == errors_a);

        if (soft_encoded) {
            size_t step = 0;
            while (step < inner_steps) {
                size_t rem = inner_steps - step;
                size_t until_renorm = renorm_iv - hb->renormalize_counter;
                size_t until_tb = cap - hb->len;
                size_t chunk = rem;
                if (until_renorm < chunk) chunk = until_renorm;
                if (until_tb < chunk) chunk = until_tb;

                size_t soft_off = (inner_start + step) * rc->rate;
                size_t soft_rem = num_encoded_bits - soft_off;

                if (rc->highbit == 64) {
                    uint16_t *cur = read_is_a ? errors_a : errors_b;
                    libcorrect_rattle_viterbi_inner_k7_soft_opt(
                        soft_encoded + soft_off, soft_rem,
                        rc->sym_b, 4 * rc->highbit,
                        cur, rc->numstates,
                        rc->hist_flat, hist_total,
                        rc->rate, hb->index, cap, chunk);
                } else if (rc->highbit == 256 && rc->rate == 2) {
                    read_is_a = libcorrect_rattle_viterbi_inner_k9_soft_r2_opt(
                        soft_encoded + soft_off, soft_rem,
                        rc->sym_b, 4 * rc->highbit,
                        errors_a, rc->numstates,
                        errors_b, rc->numstates,
                        rc->hist_flat, hist_total,
                        hb->index, cap, chunk, (uint8_t)read_is_a) != 0;
                } else {
                    read_is_a = libcorrect_rattle_viterbi_inner_block_soft_opt(
                        soft_encoded + soft_off, soft_rem, rc->rate,
                        rc->low_sym, rc->highbit,
                        rc->high_sym, rc->highbit,
                        errors_a, rc->numstates,
                        errors_b, rc->numstates,
                        rc->hist_flat, hist_total,
                        rc->highbit, hb->index, cap, chunk, (uint8_t)read_is_a) != 0;
                }

                hb->index = (unsigned int)((hb->index + chunk) % cap);
                hb->renormalize_counter += (unsigned int)chunk;
                hb->len += (unsigned int)chunk;

                uint16_t *cur = read_is_a ? errors_a : errors_b;
                if (hb->renormalize_counter == renorm_iv) {
                    hb->renormalize_counter = 0;
                    size_t best = libcorrect_rattle_viterbi_search_and_renorm_opt(
                        cur, rc->numstates, rc->highbit, 1);
                    if (hb->len == cap) {
                        history_buffer_traceback(hb, (shift_register_t)best,
                                                 (unsigned int)min_tb, conv->bit_writer);
                    }
                } else if (hb->len == cap) {
                    size_t best = libcorrect_rattle_viterbi_search_and_renorm_opt(
                        cur, rc->numstates, rc->highbit, 0);
                    history_buffer_traceback(hb, (shift_register_t)best,
                                             (unsigned int)min_tb, conv->bit_writer);
                }
                step += chunk;
            }
        } else {
            if (rc->hard_syms_cap < inner_steps) {
                uint8_t *nb = (uint8_t *)realloc(rc->hard_syms, inner_steps);
                if (!nb) return -1;
                rc->hard_syms = nb;
                rc->hard_syms_cap = inner_steps;
            }
            for (size_t i = 0; i < inner_steps; i++) {
                rc->hard_syms[i] = (uint8_t)bit_reader_read(conv->bit_reader, (unsigned int)rc->rate);
            }
            size_t step = 0;
            while (step < inner_steps) {
                size_t rem = inner_steps - step;
                size_t until_renorm = renorm_iv - hb->renormalize_counter;
                size_t until_tb = cap - hb->len;
                size_t chunk = rem;
                if (until_renorm < chunk) chunk = until_renorm;
                if (until_tb < chunk) chunk = until_tb;

                if (rc->highbit == 64) {
                    uint16_t *cur = read_is_a ? errors_a : errors_b;
                    libcorrect_rattle_viterbi_inner_k7_hard_opt(
                        rc->hard_syms + step, inner_steps - step,
                        rc->sym_u8, 2 * rc->highbit,
                        cur, rc->numstates,
                        rc->hist_flat, hist_total,
                        rc->rate, hb->index, cap, chunk);
                } else {
                    read_is_a = libcorrect_rattle_viterbi_inner_block_hard_opt(
                        rc->hard_syms + step, inner_steps - step, rc->rate,
                        rc->low_sym, rc->highbit,
                        rc->high_sym, rc->highbit,
                        errors_a, rc->numstates,
                        errors_b, rc->numstates,
                        rc->hist_flat, hist_total,
                        rc->highbit, hb->index, cap, chunk, (uint8_t)read_is_a) != 0;
                }

                hb->index = (unsigned int)((hb->index + chunk) % cap);
                hb->renormalize_counter += (unsigned int)chunk;
                hb->len += (unsigned int)chunk;

                uint16_t *cur = read_is_a ? errors_a : errors_b;
                if (hb->renormalize_counter == renorm_iv) {
                    hb->renormalize_counter = 0;
                    size_t best = libcorrect_rattle_viterbi_search_and_renorm_opt(
                        cur, rc->numstates, rc->highbit, 1);
                    if (hb->len == cap) {
                        history_buffer_traceback(hb, (shift_register_t)best,
                                                 (unsigned int)min_tb, conv->bit_writer);
                    }
                } else if (hb->len == cap) {
                    size_t best = libcorrect_rattle_viterbi_search_and_renorm_opt(
                        cur, rc->numstates, rc->highbit, 0);
                    history_buffer_traceback(hb, (shift_register_t)best,
                                             (unsigned int)min_tb, conv->bit_writer);
                }
                step += chunk;
            }
        }

        if (read_is_a) {
            conv->errors->index = 1;
            conv->errors->read_errors = errors_a;
            conv->errors->write_errors = errors_b;
        } else {
            conv->errors->index = 0;
            conv->errors->read_errors = errors_b;
            conv->errors->write_errors = errors_a;
        }
    }

    convolutional_decode_tail(conv, (unsigned int)sets, soft_encoded);
    history_buffer_flush(conv->history_buffer, conv->bit_writer);
    return (ssize_t)bit_writer_length(conv->bit_writer);
}

/* ---- Convolutional (portable) public API ---- */

correct_convolutional *correct_convolutional_create(
    size_t inv_rate, size_t order, const correct_convolutional_polynomial_t *poly) {
    correct_convolutional *c = stock_correct_convolutional_create(inv_rate, order, poly);
    if (c && has_avx2() && (inv_rate == 2 || inv_rate == 3) && order >= 5 && order <= 12) {
        rattle_conv_t *rc = rattle_conv_create(c);
        if (rc) slot_put(c, rc);
    }
    return c;
}

void correct_convolutional_destroy(correct_convolutional *conv) {
    rattle_conv_t *rc = (rattle_conv_t *)slot_take(conv);
    rattle_conv_destroy(conv, rc);
    stock_correct_convolutional_destroy(conv);
}

size_t correct_convolutional_encode(correct_convolutional *conv, const uint8_t *msg,
                                    size_t msg_len, uint8_t *encoded) {
    rattle_conv_t *rc = (rattle_conv_t *)slot_get(conv);
    if (rc && msg_len <= 65536) {
        return rattle_conv_encode_impl(conv, rc, msg, msg_len, encoded);
    }
    return stock_correct_convolutional_encode(conv, msg, msg_len, encoded);
}

ssize_t correct_convolutional_decode(correct_convolutional *conv, const uint8_t *encoded,
                                     size_t num_encoded_bits, uint8_t *msg) {
    rattle_conv_t *rc = (rattle_conv_t *)slot_get(conv);
    if (rc && (rc->highbit % 16 == 0) && (num_encoded_bits / rc->rate) >= 2 * rc->order) {
        return rattle_conv_decode_impl(conv, rc, encoded, NULL, num_encoded_bits, msg, false);
    }
    return stock_correct_convolutional_decode(conv, encoded, num_encoded_bits, msg);
}

ssize_t correct_convolutional_decode_soft(correct_convolutional *conv,
                                          const correct_convolutional_soft_t *encoded,
                                          size_t num_encoded_bits, uint8_t *msg) {
    rattle_conv_t *rc = (rattle_conv_t *)slot_get(conv);
    if (rc && (rc->highbit % 16 == 0) && (num_encoded_bits / rc->rate) >= 2 * rc->order) {
        return rattle_conv_decode_impl(conv, rc, NULL, encoded, num_encoded_bits, msg, false);
    }
    return stock_correct_convolutional_decode_soft(conv, encoded, num_encoded_bits, msg);
}

/* ---- Convolutional (SSE) public API ---- */

correct_convolutional_sse *correct_convolutional_sse_create(
    size_t rate, size_t order, const correct_convolutional_polynomial_t *poly) {
    correct_convolutional_sse *c = stock_correct_convolutional_sse_create(rate, order, poly);
    if (c && has_avx2() && (rate == 2 || rate == 3) && order >= 5 && order <= 12) {
        rattle_conv_t *rc = rattle_conv_create(&c->base_conv);
        if (rc) slot_put(c, rc);
    }
    return c;
}

void correct_convolutional_sse_destroy(correct_convolutional_sse *conv) {
    rattle_conv_t *rc = (rattle_conv_t *)slot_take(conv);
    rattle_conv_destroy(conv ? &conv->base_conv : NULL, rc);
    stock_correct_convolutional_sse_destroy(conv);
}

size_t correct_convolutional_sse_encode(correct_convolutional_sse *conv, const uint8_t *msg,
                                        size_t msg_len, uint8_t *encoded) {
    rattle_conv_t *rc = (rattle_conv_t *)slot_get(conv);
    if (rc && msg_len <= 65536) {
        return rattle_conv_encode_impl(&conv->base_conv, rc, msg, msg_len, encoded);
    }
    return stock_correct_convolutional_sse_encode(conv, msg, msg_len, encoded);
}

ssize_t correct_convolutional_sse_decode(correct_convolutional_sse *conv, const uint8_t *encoded,
                                         size_t num_encoded_bits, uint8_t *msg) {
    rattle_conv_t *rc = (rattle_conv_t *)slot_get(conv);
    if (rc && (rc->highbit % 16 == 0) && (num_encoded_bits / rc->rate) >= 2 * rc->order) {
        return rattle_conv_decode_impl(&conv->base_conv, rc, encoded, NULL, num_encoded_bits, msg, true);
    }
    return stock_correct_convolutional_sse_decode(conv, encoded, num_encoded_bits, msg);
}

ssize_t correct_convolutional_sse_decode_soft(correct_convolutional_sse *conv,
                                              const correct_convolutional_soft_t *encoded,
                                              size_t num_encoded_bits, uint8_t *msg) {
    rattle_conv_t *rc = (rattle_conv_t *)slot_get(conv);
    if (rc && (rc->highbit % 16 == 0) && (num_encoded_bits / rc->rate) >= 2 * rc->order) {
        return rattle_conv_decode_impl(&conv->base_conv, rc, NULL, encoded, num_encoded_bits, msg, true);
    }
    return stock_correct_convolutional_sse_decode_soft(conv, encoded, num_encoded_bits, msg);
}
