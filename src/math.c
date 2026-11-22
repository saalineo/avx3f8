#include <stdint.h>
#include "math.h"

int avx2_fma_selftest(void) {
    float a[8] __attribute__((aligned(32))) = {1, 2, 3, 4, 5, 6, 7, 8};
    float b[8] __attribute__((aligned(32))) = {2, 2, 2, 2, 2, 2, 2, 2};
    float c[8] __attribute__((aligned(32))) = {.25f, .25f, .25f, .25f, .25f, .25f, .25f, .25f};
    __asm__ volatile(
        "vmovaps %1,%%ymm0\n vmovaps %2,%%ymm1\n vmovaps %0,%%ymm2\n"
        "vfmadd231ps %%ymm1,%%ymm0,%%ymm2\n vmovaps %%ymm2,%0\n vzeroupper"
        : "+m"(c) : "m"(a), "m"(b) : "ymm0", "ymm1", "ymm2", "memory");
    float s = 0;
    for (int i = 0; i < 8; i++) s += c[i];
    return (int)(s * 1000);
}

float av_sqrtf(float x) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))); }
float av_fabsf(float x) { union { float f; uint32_t u; } v = { x }; v.u &= 0x7FFFFFFFu; return v.f; }
float av_expf(float x) { return _mm_cvtss_f32(_mm256_castps256_ps128(av_exp256_ps(_mm256_set1_ps(x)))); }

/* sin/cos of a float via double: fdlibm-style pi/2 reduction (valid to |x| ~ 1e6) + Taylor to r^15 on |r|<=pi/4. */
static void sincos_d(float xf, double *s, double *c) {
    const double pio2_1 = 1.57079632673412561417e+00, pio2_1t = 6.07710050650619224932e-11, inv = 0.636619772367581343;
    double x = xf, kd = x * inv;
    long k = (long)(kd < 0 ? kd - 0.5 : kd + 0.5);
    double r = (x - (double)k * pio2_1) - (double)k * pio2_1t, r2 = r * r;
    double sn = r * (1 + r2 * (-1.0 / 6 + r2 * (1.0 / 120 + r2 * (-1.0 / 5040 + r2 * (1.0 / 362880 +
                r2 * (-1.0 / 39916800 + r2 * (1.0 / 6227020800.0 + r2 * (-1.0 / 1307674368000.0))))))));
    double cs = 1 + r2 * (-0.5 + r2 * (1.0 / 24 + r2 * (-1.0 / 720 + r2 * (1.0 / 40320 + r2 * (-1.0 / 3628800 +
                r2 * (1.0 / 479001600.0 + r2 * (-1.0 / 87178291200.0)))))));
    switch (k & 3) {
    case 0: *s = sn; *c = cs; break;
    case 1: *s = cs; *c = -sn; break;
    case 2: *s = -sn; *c = -cs; break;
    default: *s = -cs; *c = sn; break;
    }
}
float av_sinf(float x) { double s, c; sincos_d(x, &s, &c); return (float)s; }
float av_cosf(float x) { double s, c; sincos_d(x, &s, &c); return (float)c; }

static double exp_d(double t) {
    const double ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10;
    if (t > 709) return 1e308 * 10;   /* +inf */
    if (t < -745) return 0;
    double kd = t * 1.44269504088896340736;
    long k = (long)(kd < 0 ? kd - 0.5 : kd + 0.5);
    double r = (t - (double)k * ln2_hi) - (double)k * ln2_lo, p = 1;
    for (int i = 14; i >= 1; i--) p = 1 + r * p / i;   /* Taylor, |r|<=0.35 */
    union { double d; uint64_t u; } s = { 0 };
    s.u = (uint64_t)(k + 1023) << 52;
    return p * s.d;
}
static double log_d(double x) {   /* x > 0, normal */
    union { double d; uint64_t u; } v = { x };
    long e = (long)((v.u >> 52) & 0x7FF) - 1023;
    v.u = (v.u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m = v.d;
    if (m > 1.4142135623730951) { m *= 0.5; e++; }
    double z = (m - 1) / (m + 1), z2 = z * z, p = 0;
    for (int i = 25; i >= 1; i -= 2) p = 1.0 / i + z2 * p;
    return 2 * z * p + (double)e * 0.69314718055994530942;
}
float av_powf(float x, float y) { return (float)exp_d((double)y * log_d((double)x)); }
