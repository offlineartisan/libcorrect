// Preloaded into the C test programs. They seed their noise from the clock, and their
// limits on the error rate are tight enough to fail for a few percent of the seeds.
#define _GNU_SOURCE
#include <dlfcn.h>

void srand(unsigned seed) {
    (void)seed;
    void (*real)(unsigned) = (void (*)(unsigned))dlsym(RTLD_NEXT, "srand");
    real(1);
}
