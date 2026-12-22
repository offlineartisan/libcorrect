/*
 * Arm B1 (Proved Rattle Opt) Reed-Solomon adapter for libcorrect.so.
 *
 * Dispatches hot Reed-Solomon (LFSR encode, syndromes, Chien search) paths to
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
#include "correct/reed-solomon/encode.h"

/* ---- Proved Rattle Opt C ABI (`liblibcorrect_rattle.so`) ---- */
extern void libcorrect_rattle_rs_encode_lfsr_opt(
    const uint8_t *msg_ptr, size_t msg_len,
    const uint8_t *gen_mul_ptr, size_t gen_mul_len,
    size_t min_dist,
    uint8_t *encoded_ptr, size_t encoded_len);

extern uint8_t libcorrect_rattle_rs_syndromes_opt(
    const uint8_t *received_ptr, size_t received_len,
    const uint8_t *gf_mul_lo_ptr, size_t gf_mul_lo_len,
    const uint8_t *gf_mul_hi_ptr, size_t gf_mul_hi_len,
    const uint8_t *root_pow_t_ptr, size_t root_pow_t_len,
    uint8_t *syndromes_ptr, size_t syndromes_len,
    size_t block_len, size_t min_dist);

extern size_t libcorrect_rattle_rs_chien_search_opt(
    const uint8_t *locator_ptr, size_t locator_len, size_t order,
    const uint8_t *gf_mul_lo_ptr, size_t gf_mul_lo_len,
    const uint8_t *gf_mul_hi_ptr, size_t gf_mul_hi_len,
    const uint8_t *elem_pow_t_ptr, size_t elem_pow_t_len,
    uint8_t *roots_out_ptr, size_t roots_out_len,
    size_t num_skip);

/* ---- Stock renamed entry points for fallback ---- */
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

/* Internal libcorrect helpers already linked from unmodified upstream objects */
extern void correct_reed_solomon_decoder_create(correct_reed_solomon *rs);
extern void reed_solomon_find_error_values(correct_reed_solomon *rs);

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
    size_t block_length;
    size_t min_distance;
    uint8_t gf_mul_lo[256 * 16];
    uint8_t gf_mul_hi[256 * 16];
    uint8_t *root_pow_t;
    uint8_t *elem_pow_t;
    uint8_t *gen_mul_table;
    uint8_t root_to_location[256];
} rattle_rs_t;

static rattle_rs_t *rattle_rs_create(const correct_reed_solomon *rs) {
    size_t bl = rs->block_length;
    size_t d = rs->min_distance;
    rattle_rs_t *rr = (rattle_rs_t *)calloc(1, sizeof(rattle_rs_t));
    if (!rr) return NULL;
    rr->block_length = bl;
    rr->min_distance = d;
    rr->root_pow_t = (uint8_t *)malloc(bl * d);
    rr->elem_pow_t = (uint8_t *)malloc((d + 1) * 256);
    rr->gen_mul_table = (uint8_t *)malloc(256 * d);
    if (!rr->root_pow_t || !rr->elem_pow_t || !rr->gen_mul_table) {
        free(rr->root_pow_t);
        free(rr->elem_pow_t);
        free(rr->gen_mul_table);
        free(rr);
        return NULL;
    }

    for (unsigned int a = 0; a < 256; a++) {
        for (unsigned int n = 0; n < 16; n++) {
            rr->gf_mul_lo[a * 16 + n] = field_mul(rs->field, (uint8_t)a, (uint8_t)n);
            rr->gf_mul_hi[a * 16 + n] = field_mul(rs->field, (uint8_t)a, (uint8_t)(n << 4));
        }
    }

    for (size_t k = 0; k < d; k++) {
        uint8_t cur = 1;
        uint8_t root = rs->generator_roots[k];
        for (size_t i = 0; i < bl; i++) {
            rr->root_pow_t[i * d + k] = cur;
            cur = field_mul(rs->field, cur, root);
        }
    }

    for (unsigned int x = 0; x < 256; x++) {
        rr->elem_pow_t[x] = 1;
        uint8_t cur = 1;
        for (size_t j = 1; j <= d; j++) {
            cur = field_mul(rs->field, cur, (uint8_t)x);
            rr->elem_pow_t[j * 256 + x] = cur;
        }
    }

    for (unsigned int fb = 0; fb < 256; fb++) {
        for (size_t k = 0; k < d; k++) {
            rr->gen_mul_table[fb * d + k] = field_mul(rs->field, (uint8_t)fb, rs->generator.coeff[k]);
        }
    }

    for (unsigned int root = 1; root < 256; root++) {
        field_operation_t loc = field_div(rs->field, 1, (uint8_t)root);
        for (field_operation_t j = 0; j < 256; j++) {
            if (field_pow(rs->field, (uint8_t)j, rs->generator_root_gap) == loc) {
                rr->root_to_location[root] = rs->field.log[j];
                break;
            }
        }
    }

    return rr;
}

static void rattle_rs_destroy(rattle_rs_t *rr) {
    if (!rr) return;
    free(rr->root_pow_t);
    free(rr->elem_pow_t);
    free(rr->gen_mul_table);
    free(rr);
}

static unsigned int bm_find_error_locator(correct_reed_solomon *rs, size_t num_erasures) {
    unsigned int numerrors = 0;
    memset(rs->error_locator.coeff, 0, (rs->min_distance + 1) * sizeof(field_element_t));
    rs->error_locator.coeff[0] = 1;
    rs->error_locator.order = 0;
    memcpy(rs->last_error_locator.coeff, rs->error_locator.coeff,
           (rs->min_distance + 1) * sizeof(field_element_t));
    rs->last_error_locator.order = 0;

    field_element_t last_discrepancy = 1;
    unsigned int delay_length = 1;

    for (unsigned int i = 0; i < rs->min_distance - num_erasures; i++) {
        field_element_t discrepancy = rs->syndromes[i];
        for (unsigned int j = 1; j <= numerrors; j++) {
            discrepancy = field_add(rs->field, discrepancy,
                                    field_mul(rs->field, rs->error_locator.coeff[j],
                                              rs->syndromes[i - j]));
        }
        if (!discrepancy) {
            delay_length++;
            continue;
        }
        if (2 * numerrors <= i) {
            for (int j = (int)rs->last_error_locator.order; j >= 0; j--) {
                rs->last_error_locator.coeff[j + (int)delay_length] = field_div(
                    rs->field, field_mul(rs->field, rs->last_error_locator.coeff[j], discrepancy),
                    last_discrepancy);
            }
            for (int j = (int)delay_length - 1; j >= 0; j--) {
                rs->last_error_locator.coeff[j] = 0;
            }
            for (int j = 0; j <= (int)(rs->last_error_locator.order + delay_length); j++) {
                field_element_t temp = rs->error_locator.coeff[j];
                rs->error_locator.coeff[j] =
                    field_add(rs->field, rs->error_locator.coeff[j], rs->last_error_locator.coeff[j]);
                rs->last_error_locator.coeff[j] = temp;
            }
            unsigned int temp_order = rs->error_locator.order;
            rs->error_locator.order = rs->last_error_locator.order + delay_length;
            rs->last_error_locator.order = temp_order;
            numerrors = i + 1 - numerrors;
            last_discrepancy = discrepancy;
            delay_length = 1;
            continue;
        }
        for (int j = (int)rs->last_error_locator.order; j >= 0; j--) {
            rs->error_locator.coeff[j + (int)delay_length] =
                field_add(rs->field, rs->error_locator.coeff[j + (int)delay_length],
                          field_div(rs->field,
                                    field_mul(rs->field, rs->last_error_locator.coeff[j], discrepancy),
                                    last_discrepancy));
        }
        if (rs->last_error_locator.order + delay_length > rs->error_locator.order) {
            rs->error_locator.order = rs->last_error_locator.order + delay_length;
        }
        delay_length++;
    }
    return rs->error_locator.order;
}

correct_reed_solomon *correct_reed_solomon_create(
    uint16_t primitive_polynomial, uint8_t first_consecutive_root,
    uint8_t generator_root_gap, size_t num_roots) {
    correct_reed_solomon *rs = stock_correct_reed_solomon_create(
        primitive_polynomial, first_consecutive_root, generator_root_gap, num_roots);
    if (rs && has_avx2() && (num_roots == 16 || num_roots == 32)) {
        rattle_rs_t *rr = rattle_rs_create(rs);
        if (rr) slot_put(rs, rr);
    }
    return rs;
}

void correct_reed_solomon_destroy(correct_reed_solomon *rs) {
    rattle_rs_t *rr = (rattle_rs_t *)slot_take(rs);
    rattle_rs_destroy(rr);
    stock_correct_reed_solomon_destroy(rs);
}

ssize_t correct_reed_solomon_encode(correct_reed_solomon *rs, const uint8_t *msg,
                                    size_t msg_length, uint8_t *encoded) {
    rattle_rs_t *rr = (rattle_rs_t *)slot_get(rs);
    if (!rr) {
        return stock_correct_reed_solomon_encode(rs, msg, msg_length, encoded);
    }
    if (msg_length > rs->message_length) {
        return -1;
    }
    uint8_t msg_buf[255];
    if (msg_length > 0) {
        memcpy(msg_buf, msg, msg_length);
    }
    libcorrect_rattle_rs_encode_lfsr_opt(
        msg_buf, msg_length,
        rr->gen_mul_table, 256 * rr->min_distance,
        rr->min_distance,
        encoded, msg_length + rr->min_distance);
    return (ssize_t)rs->block_length;
}

ssize_t correct_reed_solomon_decode(correct_reed_solomon *rs, const uint8_t *encoded,
                                    size_t encoded_length, uint8_t *msg) {
    rattle_rs_t *rr = (rattle_rs_t *)slot_get(rs);
    if (!rr) {
        return stock_correct_reed_solomon_decode(rs, encoded, encoded_length, msg);
    }
    if (encoded_length > rs->block_length || encoded_length < rs->min_distance) {
        return -1;
    }
    size_t msg_length = encoded_length - rs->min_distance;
    size_t pad_length = rs->block_length - encoded_length;
    if (!rs->has_init_decode) {
        correct_reed_solomon_decoder_create(rs);
    }

    for (size_t i = 0; i < encoded_length; i++) {
        rs->received_polynomial.coeff[i] = encoded[encoded_length - (i + 1)];
    }
    if (pad_length > 0) {
        memset(rs->received_polynomial.coeff + encoded_length, 0, pad_length);
    }

    uint8_t all_zero = libcorrect_rattle_rs_syndromes_opt(
        rs->received_polynomial.coeff, rs->block_length,
        rr->gf_mul_lo, 256 * 16,
        rr->gf_mul_hi, 256 * 16,
        rr->root_pow_t, rs->block_length * rs->min_distance,
        rs->syndromes, rs->min_distance,
        rs->block_length, rs->min_distance);

    if (all_zero) {
        for (size_t i = 0; i < msg_length; i++) {
            msg[i] = rs->received_polynomial.coeff[encoded_length - (i + 1)];
        }
        return (ssize_t)msg_length;
    }

    unsigned int order = bm_find_error_locator(rs, 0);
    rs->error_locator.order = order;

    memset(rs->error_roots, 0, order);
    size_t found = libcorrect_rattle_rs_chien_search_opt(
        rs->error_locator.coeff, rs->min_distance + 1, order,
        rr->gf_mul_lo, 256 * 16,
        rr->gf_mul_hi, 256 * 16,
        rr->elem_pow_t, (rs->min_distance + 1) * 256,
        rs->error_roots, 2 * rs->min_distance, 0);
    if (found != order) {
        return -1;
    }

    for (unsigned int i = 0; i < order; i++) {
        uint8_t r = rs->error_roots[i];
        if (r != 0) {
            rs->error_locations[i] = rr->root_to_location[r];
        }
    }

    reed_solomon_find_error_values(rs);

    for (unsigned int i = 0; i < order; i++) {
        rs->received_polynomial.coeff[rs->error_locations[i]] =
            field_sub(rs->field, rs->received_polynomial.coeff[rs->error_locations[i]], rs->error_vals[i]);
    }
    for (size_t i = 0; i < msg_length; i++) {
        msg[i] = rs->received_polynomial.coeff[encoded_length - (i + 1)];
    }
    return (ssize_t)msg_length;
}

ssize_t correct_reed_solomon_decode_with_erasures(
    correct_reed_solomon *rs, const uint8_t *encoded, size_t encoded_length,
    const uint8_t *erasure_locations, size_t erasure_length, uint8_t *msg) {
    if (!erasure_length) {
        return correct_reed_solomon_decode(rs, encoded, encoded_length, msg);
    }
    rattle_rs_t *rr = (rattle_rs_t *)slot_get(rs);
    if (!rr) {
        return stock_correct_reed_solomon_decode_with_erasures(
            rs, encoded, encoded_length, erasure_locations, erasure_length, msg);
    }
    if (encoded_length > rs->block_length || erasure_length > rs->min_distance ||
        encoded_length < rs->min_distance) {
        return -1;
    }
    size_t msg_length = encoded_length - rs->min_distance;
    size_t pad_length = rs->block_length - encoded_length;
    if (!rs->has_init_decode) {
        correct_reed_solomon_decoder_create(rs);
    }

    for (size_t i = 0; i < encoded_length; i++) {
        rs->received_polynomial.coeff[i] = encoded[encoded_length - (i + 1)];
    }
    if (pad_length > 0) {
        memset(rs->received_polynomial.coeff + encoded_length, 0, pad_length);
    }

    for (size_t i = 0; i < erasure_length; i++) {
        rs->error_locations[i] = (uint8_t)(rs->block_length - (erasure_locations[i] + pad_length + 1));
    }
    for (size_t i = 0; i < erasure_length; i++) {
        uint8_t loc = field_pow(rs->field, rs->field.exp[rs->error_locations[i]], rs->generator_root_gap);
        rs->error_roots[i] = field_div(rs->field, 1, loc);
    }
    rs->erasure_locator = polynomial_init_from_roots(
        rs->field, (unsigned int)erasure_length, rs->error_roots,
        rs->erasure_locator, rs->init_from_roots_scratch);

    uint8_t all_zero = libcorrect_rattle_rs_syndromes_opt(
        rs->received_polynomial.coeff, rs->block_length,
        rr->gf_mul_lo, 256 * 16,
        rr->gf_mul_hi, 256 * 16,
        rr->root_pow_t, rs->block_length * rs->min_distance,
        rs->syndromes, rs->min_distance,
        rs->block_length, rs->min_distance);
    if (all_zero) {
        for (size_t i = 0; i < msg_length; i++) {
            msg[i] = rs->received_polynomial.coeff[encoded_length - (i + 1)];
        }
        return (ssize_t)msg_length;
    }

    polynomial_t syn_poly = { rs->syndromes, (unsigned int)(rs->min_distance - 1) };
    polynomial_t mod_poly = { rs->modified_syndromes, (unsigned int)(rs->min_distance - 1) };
    polynomial_mul(rs->field, rs->erasure_locator, syn_poly, mod_poly);

    uint8_t syn_copy[256];
    memcpy(syn_copy, rs->syndromes, rs->min_distance);
    for (size_t i = erasure_length; i < rs->min_distance; i++) {
        rs->syndromes[i - erasure_length] = rs->modified_syndromes[i];
    }

    unsigned int order = bm_find_error_locator(rs, erasure_length);
    rs->error_locator.order = order;

    memset(rs->error_roots + erasure_length, 0, order);
    size_t found = libcorrect_rattle_rs_chien_search_opt(
        rs->error_locator.coeff, rs->min_distance + 1, order,
        rr->gf_mul_lo, 256 * 16,
        rr->gf_mul_hi, 256 * 16,
        rr->elem_pow_t, (rs->min_distance + 1) * 256,
        rs->error_roots, 2 * rs->min_distance, erasure_length);
    if (found != order + erasure_length) {
        return -1;
    }

    polynomial_t temp_poly = polynomial_create(order + (unsigned int)erasure_length);
    polynomial_mul(rs->field, rs->erasure_locator, rs->error_locator, temp_poly);
    polynomial_t placeholder = rs->error_locator;
    rs->error_locator = temp_poly;

    for (unsigned int i = 0; i < rs->error_locator.order; i++) {
        uint8_t r = rs->error_roots[i];
        if (r != 0) {
            rs->error_locations[i] = rr->root_to_location[r];
        }
    }

    memcpy(rs->syndromes, syn_copy, rs->min_distance);
    reed_solomon_find_error_values(rs);

    for (unsigned int i = 0; i < rs->error_locator.order; i++) {
        rs->received_polynomial.coeff[rs->error_locations[i]] =
            field_sub(rs->field, rs->received_polynomial.coeff[rs->error_locations[i]], rs->error_vals[i]);
    }
    rs->error_locator = placeholder;
    for (size_t i = 0; i < msg_length; i++) {
        msg[i] = rs->received_polynomial.coeff[encoded_length - (i + 1)];
    }
    polynomial_destroy(temp_poly);
    return (ssize_t)msg_length;
}
