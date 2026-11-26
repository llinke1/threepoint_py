// BiHalofit matter bispectrum, equations of Takahashi et al. 2020 (arXiv:1911.07886)

#include <math.h>
#include <stdlib.h>
#include <string.h>

// The math.h of macOS defines M_PI also in strict C99
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define LN10 2.30258509299404568402

#define INLINE static inline __attribute__((always_inline))

// One version per instruction set, chosen at load time
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define CLONES
#endif

// Fit parameters at fixed redshift, as ln(x) where they enter exponents
typedef struct {
    double rnl, lnrnl, amp1h, lna0, a1, gamma, lnb, c, lnalpha0, alpha1, alphamax, lnbeta0, beta1;
    double d, e;
    double lnk0, inv_dlnk;
    int nk;
    const double *lnpe;
} FitParams;

// One of the two outer sides and the factors that only depend on it
typedef struct {
    double k, lnk, q, lnq, pe, f1h, f3h;
} Side;

INLINE double exp10d(double x){
    return exp(LN10*x);
}

// ln P_E, cubic (Catmull-Rom) in ln k and a power law beyond the table
INLINE double get_lnpe(const FitParams *p, double lnk){

    double t = (lnk-p->lnk0)*p->inv_dlnk;
    int i = (int)t;
    if (i<0) i = 0;
    if (i>p->nk-2) i = p->nk-2;
    const double *y = p->lnpe+i;
    double w = t-i, dy = y[1]-y[0];
    if (i<1 || i>p->nk-3) return y[0] + w*dy;
    double d0 = .5*(y[1]-y[-1]), d1 = .5*(y[2]-y[0]);
    return y[0] + w*(d0 + w*(3.*dy-2.*d0-d1 + w*(d0+d1-2.*dy)));
}

// Suppression factors of a side in the 1-halo (B4) and in the 3-halo term (B6)
INLINE double get_f1h(const FitParams *p, double q){
    return p->c*q/(1.+p->c*q);
}

INLINE double get_f3h(const FitParams *p, double q){
    return 1./(1.+p->e*q);
}

// Double power law of a side in the 1-halo term (B4)
INLINE double get_halo1(double lna, double lnb, double alpha, double beta, double lnq){
    return exp(lna+alpha*lnq) + exp(lnb+beta*lnq);
}

// F_2 kernel of two sides from their dot product and squared lengths
INLINE double get_F2(double dot, double ka2, double kb2){
    return 5./7. + dot/(ka2*kb2)*(.5*(ka2+kb2) + 2./7.*dot);
}

// Side of length k with its enhanced spectrum and suppression factors
INLINE Side get_side(const FitParams *p, double k){
    double lnk = log(k), q = k*p->rnl;
    return (Side){k, lnk, q, lnk+p->lnrnl, exp(get_lnpe(p, lnk)), get_f1h(p, q), get_f3h(p, q)};
}

// R_NL = 1/k_NL (B1), n_eff (B2) and sigma_8 of the linear spectrum
CLONES
void bihalofit_scales(double lnk0, double dlnk, const double *lnp, int nk, double *scales){

    double norm = dlnk/(2.*M_PI*M_PI);
    double lnr = 0., neff = 0., sig8 = 0.;
    // Newton iteration for ln sigma^2(R) = 0, whose slope in lnR is -(n_eff+3)
    for (int it=0; it<100; it++){
        double sig2 = 0., dsig2 = 0.;
        #pragma omp simd reduction(+:sig2,dsig2)
        for (int i=0; i<nk; i++){
            double lnk = lnk0 + i*dlnk;
            double x2 = exp(2.*(lnk+lnr));
            double f = exp(3.*lnk+lnp[i]-x2);
            sig2 += f;
            dsig2 += 2.*x2*f;
        }
        neff = dsig2/sig2 - 3.;
        double step = log(norm*sig2)/(neff+3.);
        lnr += step;
        if (fabs(step)<1e-12) break;
    }
    #pragma omp simd reduction(+:sig8)
    for (int i=0; i<nk; i++){
        double lnk = lnk0 + i*dlnk, x = 8.*exp(lnk);
        double w = 3.*(sin(x)-x*cos(x))/(x*x*x);
        sig8 += w*w*exp(3.*lnk+lnp[i]);
    }
    scales[0] = exp(lnr);
    scales[1] = neff;
    scales[2] = sqrt(norm*sig8);
}

// Fit parameters (B8, B10) and table of the enhanced spectrum (B6)
static FitParams get_params(double lnk0, double dlnk, const double *lnp, int nk,
                            const double *scales, double om_z, double n_s, int tree,
                            double *lnpe){

    double n = scales[1], n2 = n*n, n3 = n2*n;
    double s = log10(scales[2]), s2 = s*s, s3 = s2*s;
    FitParams p = {
        .rnl = scales[0], .lnrnl = log(scales[0]), .amp1h = tree ? 0. : 1.,
        .lna0 = LN10*(-2.167 - 2.944*s - 1.106*s2 - 2.865*s3), .a1 = -LN10*.310,
        .gamma = exp10d(.182 + .57*n),
        .lnb = LN10*(-3.428 - 2.681*s + 1.624*s2 - .095*s3),
        .c = exp10d(.159 - 1.107*n),
        .lnalpha0 = LN10*(-4.348 - 3.006*n - .5745*n2), .alpha1 = LN10*exp10d(-.9 + .2*n),
        .alphamax = 1. - 2./3.*n_s,
        .lnbeta0 = LN10*(-1.731 - 2.845*n - 1.4995*n2 - .2811*n3), .beta1 = LN10*.007,
        .d = tree ? 0. : exp10d(-.483 + .892*s - .086*om_z),
        .e = tree ? 0. : exp10d(-.632 + .646*n),
        .lnk0 = lnk0, .inv_dlnk = 1./dlnk, .nk = nk, .lnpe = lnpe};

    double f = exp10d(-10.533 - 16.838*n - 9.3048*n2 - 1.8263*n3);
    double g = exp10d(2.787 + 2.405*n + .4577*n2);
    double h = exp10d(-1.118 - .394*n);
    double m = exp10d(-2.605 - 2.434*s + 5.71*s2);
    double nn = exp10d(-4.468 - 3.08*s + 1.035*s2);
    double mu = exp10d(15.312 + 22.977*n + 10.9579*n2 + 1.6586*n3);
    double nu = exp10d(1.347 + 1.246*n + .4525*n2);
    double pn3 = exp10d(3.*(.071 - .433*n));
    for (int i=0; i<nk; i++){
        double lnq = lnk0 + i*dlnk + p.lnrnl, q = exp(lnq);
        double pe = (1.+f*q*q)/(1.+g*q+h*q*q)*exp(lnp[i])
                    + 1./((m*exp(mu*lnq)+nn*exp(nu*lnq))*(1.+1./(pn3*q*q*q)));
        lnpe[i] = tree ? lnp[i] : log(pe);
    }
    return p;
}

// Bispectrum (B3) of the two sides for all angles, as of cosh2 = cos^2(phi/2)
CLONES
static void bispectrum_row(const FitParams *p, const Side *s1, const Side *s2,
                           const double *cosh2, int nphi, double *lnk3s, double *lnpe3s,
                           double *restrict bk){

    double k1 = s1->k, k2 = s2->k, dk = k1-k2, k1k2 = k1*k2;
    double kmin12 = fmin(k1, k2), kmax12 = fmax(k1, k2);
    double lnkmin12 = fmin(s1->lnk, s2->lnk), lnkmax12 = fmax(s1->lnk, s2->lnk);
    double pre1h = p->amp1h*s1->f1h*s2->f1h;
    double pre3h = 2.*s1->f3h*s2->f3h;

    // The table lookup is kept out of the vectorised loops
    #pragma omp simd
    for (int l=0; l<nphi; l++) lnk3s[l] = .5*log(dk*dk+4.*k1k2*cosh2[l]);
    for (int l=0; l<nphi; l++) lnpe3s[l] = get_lnpe(p, lnk3s[l]);

    #pragma omp simd
    for (int l=0; l<nphi; l++){
        // k3 and the dot products are free of cancellations for squeezed triangles
        double x = 2.*k1k2*cosh2[l];
        double k32 = dk*dk + 2.*x;
        double k3 = sqrt(k32), lnk3 = lnk3s[l];
        double q3 = k3*p->rnl, pe3 = exp(lnpe3s[l]);
        double dot12 = x-k1k2, dot23 = k2*dk-x, dot31 = -k1*dk-x;

        // Parameters of the 1-halo term that depend on the triangle shape (B8, B9)
        double kmax = k3>kmax12 ? k3 : kmax12;
        double lnr1 = (k3<kmin12 ? lnk3 : lnkmin12) - (k3>kmax12 ? lnk3 : lnkmax12);
        double r2 = (k1+k2+k3)/kmax - 2.;
        double lna = p->lna0 + p->a1*exp(p->gamma*lnr1);
        double alpha = exp(p->lnalpha0 + p->alpha1*r2*r2);
        alpha = alpha<p->alphamax ? alpha : p->alphamax;
        double beta = exp(p->lnbeta0 + p->beta1*r2);

        // 1-halo (B4) and 3-halo term (B5)
        double b1h = pre1h*get_f1h(p, q3)/(
            get_halo1(lna, p->lnb, alpha, beta, s1->lnq)
            *get_halo1(lna, p->lnb, alpha, beta, s2->lnq)
            *get_halo1(lna, p->lnb, alpha, beta, lnk3+p->lnrnl));
        double b3h = pre3h*get_f3h(p, q3)*(
            (get_F2(dot12, k1*k1, k2*k2)+p->d*q3)*s1->pe*s2->pe
            + (get_F2(dot23, k2*k2, k32)+p->d*s1->q)*s2->pe*pe3
            + (get_F2(dot31, k32, k1*k1)+p->d*s2->q)*pe3*s1->pe);
        bk[l] = b1h + b3h;
    }
}

// Bispectrum on the grid (nk1, nk2, nphi) of SAS triangles, returns 1 if out of memory
int bihalofit(const double *k1, int nk1, const double *k2, int nk2, const double *phi, int nphi,
              double lnk0, double dlnk, const double *lnp, int nk, const double *scales,
              double om_z, double n_s, int tree, double *bk){

    Side *s1 = malloc((nk1+nk2)*sizeof(Side)), *s2 = s1+nk1;
    double *cosh2 = malloc((3*nphi+nk)*sizeof(double));
    double *lnk3s = cosh2+nphi, *lnpe3s = lnk3s+nphi, *lnpe = lnpe3s+nphi;
    if (!s1 || !cosh2){
        free(s1);
        free(cosh2);
        return 1;
    }

    FitParams p = get_params(lnk0, dlnk, lnp, nk, scales, om_z, n_s, tree, lnpe);
    for (int i=0; i<nk1+nk2; i++) s1[i] = get_side(&p, i<nk1 ? k1[i] : k2[i-nk1]);
    for (int l=0; l<nphi; l++) cosh2[l] = pow(cos(.5*phi[l]), 2);

    // Bispectrum symmetric in k1 and k2
    int sym = nk1==nk2 && !memcmp(k1, k2, nk1*sizeof(double));
    for (int i=0; i<nk1; i++){
        for (int j=sym ? i : 0; j<nk2; j++){
            double *row = bk + ((size_t)i*nk2+j)*nphi;
            bispectrum_row(&p, s1+i, s2+j, cosh2, nphi, lnk3s, lnpe3s, row);
            if (sym && j>i) memcpy(bk+((size_t)j*nk2+i)*nphi, row, nphi*sizeof(double));
        }
    }
    free(s1);
    free(cosh2);
    return 0;
}

// Bispectrum of n triangles with sides k1, k2, k3, returns 1 if out of memory
int bihalofit_triangles(const double *k1, const double *k2, const double *k3, int n,
                        double lnk0, double dlnk, const double *lnp, int nk, const double *scales,
                        double om_z, double n_s, int tree, double *bk){

    double *lnpe = malloc(nk*sizeof(double));
    if (!lnpe) return 1;

    FitParams p = get_params(lnk0, dlnk, lnp, nk, scales, om_z, n_s, tree, lnpe);
    for (int i=0; i<n; i++){
        Side s1 = get_side(&p, k1[i]), s2 = get_side(&p, k2[i]);
        // cosh2 = cos^2(phi/2) of the angle between k1 and k2
        double cosh2 = (k3[i]-k1[i]+k2[i])*(k3[i]+k1[i]-k2[i])/(4.*k1[i]*k2[i]);
        double lnk3, lnpe3;
        bispectrum_row(&p, &s1, &s2, &cosh2, 1, &lnk3, &lnpe3, bk+i);
    }
    free(lnpe);
    return 0;
}
