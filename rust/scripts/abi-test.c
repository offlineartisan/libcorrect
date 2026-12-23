// Checks the parts of the C ABI that differ from ordinary use: invalid arguments,
// overlapping buffers, and codes that the C library cannot decode safely.
#include <correct-sse.h>
#include <correct.h>
#include <fec_shim.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                                \
    do {                                                                \
        if (!(condition)) {                                             \
            printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
            exit(1);                                                    \
        }                                                               \
    } while (0)

static void test_convolutional(void) {
    CHECK(!correct_convolutional_create(1, 7, correct_conv_r12_7_polynomial));
    CHECK(!correct_convolutional_create(2, 1, correct_conv_r12_7_polynomial));
    CHECK(!correct_convolutional_create(2, 17, correct_conv_r12_7_polynomial));
    CHECK(!correct_convolutional_create(2, 7, NULL));
    CHECK(!correct_convolutional_sse_create(100, 7, correct_conv_r12_7_polynomial));
    correct_convolutional_destroy(NULL);
    correct_convolutional_sse_destroy(NULL);

    correct_convolutional *conv = correct_convolutional_create(2, 7, correct_conv_r12_7_polynomial);
    uint8_t msg[100], expected[204], buffer[1632];
    for (size_t i = 0; i < sizeof(msg); i++) msg[i] = (uint8_t)(i * i + 1);
    CHECK(correct_convolutional_encode_len(conv, 100) == 1616);
    CHECK(correct_convolutional_encode(conv, msg, 100, expected) == 1616);

    // Encode and decode in place.
    memcpy(buffer, msg, 100);
    CHECK(correct_convolutional_encode(conv, buffer, 100, buffer) == 1616);
    CHECK(!memcmp(buffer, expected, 202));
    CHECK(correct_convolutional_decode(conv, buffer, 1616, buffer) == 100);
    CHECK(!memcmp(buffer, msg, 100));
    for (size_t i = 0; i < 1616; i++) buffer[i] = expected[i / 8] >> (7 - i % 8) & 1 ? 255 : 0;
    CHECK(correct_convolutional_decode_soft(conv, buffer, 1616, buffer + 50) == 100);
    CHECK(!memcmp(buffer + 50, msg, 100));

    CHECK(correct_convolutional_decode(conv, expected, 1615, buffer) == -1);
    CHECK(correct_convolutional_decode(conv, expected, 4, buffer) == -1);
    CHECK(correct_convolutional_decode_soft(conv, expected, 0, buffer) == -1);
    CHECK(correct_convolutional_encode(conv, NULL, 0, buffer) == 16);
    correct_convolutional_destroy(conv);
}

static void test_reed_solomon(void) {
    const uint16_t poly = correct_rs_primitive_polynomial_ccsds;
    CHECK(!correct_reed_solomon_create(0x11b, 1, 1, 32));
    CHECK(!correct_reed_solomon_create(poly, 1, 1, 0));
    CHECK(!correct_reed_solomon_create(poly, 1, 1, 255));
    correct_reed_solomon_destroy(NULL);

    correct_reed_solomon *rs = correct_reed_solomon_create(poly, 1, 1, 32);
    uint8_t msg[223], block[255];
    for (size_t i = 0; i < sizeof(msg); i++) msg[i] = (uint8_t)(i * 7);
    // In place, and the result is 255 even for a short block.
    memcpy(block, msg, 100);
    CHECK(correct_reed_solomon_encode(rs, block, 100, block) == 255);
    block[5] ^= 0x55;
    CHECK(correct_reed_solomon_decode(rs, block, 132, block) == 100);
    CHECK(!memcmp(block, msg, 100));
    CHECK(correct_reed_solomon_encode(rs, msg, 224, block) == -1);
    CHECK(correct_reed_solomon_decode(rs, block, 256, block) == -1);
    CHECK(correct_reed_solomon_decode(rs, block, 31, block) == -1);
    CHECK(correct_reed_solomon_decode_with_erasures(rs, block, 255, msg, 33, block) == -1);
    correct_reed_solomon_destroy(rs);

    // The C library reads and writes out of bounds here.
    rs = correct_reed_solomon_create(poly, 1, 1, 1);
    CHECK(correct_reed_solomon_encode(rs, msg, 20, block) == 255);
    block[4] ^= 9;
    const uint8_t erased = 4;
    CHECK(correct_reed_solomon_decode_with_erasures(rs, block, 21, &erased, 1, block) == 20);
    CHECK(!memcmp(block, msg, 20));
    correct_reed_solomon_destroy(rs);
}

static void test_shim(void) {
    CHECK(!init_rs_char(4, 0x187, 1, 1, 32, 0));
    CHECK(!init_rs_char(8, 0x187, 1, 1, 32, 224));
    CHECK(!init_rs_char(8, -1, 1, 1, 32, 0));
    CHECK(!init_rs_char(8, 0x187, 1, 1, -5, 0));
    free_rs_char(NULL);
    delete_viterbi27(NULL);
    void *vit = create_viterbi27(80);
    uint8_t soft[200] = {0}, out[16] = {1, 1, 1};
    init_viterbi27(vit, 0);
    // Too few symbols to decode anything, so chainback has nothing to give.
    update_viterbi27_blk(vit, soft, 3);
    chainback_viterbi27(vit, out, 24, 0);
    CHECK(out[0] == 1 && out[2] == 1);
    update_viterbi27_blk(vit, soft, 86);
    chainback_viterbi27(vit, out, 80, 0);
    CHECK(out[0] == 0 && out[9] == 0);
    delete_viterbi27(vit);
}

int main(void) {
    test_convolutional();
    test_reed_solomon();
    test_shim();
    printf("test passed\n");
    return 0;
}
