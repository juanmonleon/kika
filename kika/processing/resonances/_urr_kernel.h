/* The loops of urr_ring, included once per instruction set. The
 * accumulation of elastic, capture and fission of line is adapted from
 * PURR (unrest in purr.f90), kexp and ksincos from fdlibm, and ql_lanes from
 * LAPACK's dsterf; see NOTICE.
 *
 * URR_NAME(x) names this copy's functions; URR_TARGET is its target
 * attribute (empty for the baseline). The arithmetic is humlicek's W4, region
 * by region, with three changes that move no result beyond rounding (2e-14 of
 * the largest value on a U-235-like ladder):
 *
 * - x' = (E - Er)/Delta is formed with one multiplication by 1/Delta instead of
 *   2(E - Er)/Gamma times Gamma/(2 Delta);
 * - a complex division is one reciprocal of |d|^2 (|t| < 30 here, so |d|^2
 *   neither overflows nor underflows) instead of Smith's three divisions;
 * - the samples of a resonance, sorted, cross W4's regions in runs (the
 *   region depends on |x'| alone at fixed y), and each run is one loop over a
 *   single branch-free formula, which the compiler vectorizes. The region of
 *   every sample is decided by humlicek's own test.
 *
 * kexp and ksincos are inlined as branch-free copies valid on region IV's
 * arguments (y^2 - x'^2 > -31; |2 x' y| < 11), with the same polynomials and
 * reductions: kexp's 2^k is built exactly from k + 1.5 * 2^52, ksincos's
 * quadrant is chosen by selects. Measured 3.0-3.3x faster with AVX2, 1.3x
 * without. */

static inline double URR_NAME(kexp)(double x) URR_TARGET;
static inline double URR_NAME(kexp)(double x) {
    double k=floor(x*1.44269504088896338700+.5);
    double r=(x-k*6.93147180369123816490e-01)-k*1.90821492927058770002e-10;
    double p=1.+r*(1.+r*(1./2+r*(1./6+r*(1./24+r*(1./120+r*(1./720+r*(1./5040
             +r*(1./40320+r*(1./362880+r*(1./3628800+r*(1./39916800+r*(1./479001600
             +r*(1./6227020800.)))))))))))));
    double t=k+6755399441055744.0; uint64_t u; memcpy(&u,&t,8);
    u=(u-0x4338000000000000ULL+1023ULL)<<52; double scale; memcpy(&scale,&u,8);
    return p*scale;
}

static inline void URR_NAME(ksincos)(double a,double *sine,double *cosine) URR_TARGET;
static inline void URR_NAME(ksincos)(double a,double *sine,double *cosine) {
    double k=floor(a*6.36619772367581382433e-01+.5);
    double r=(a-k*1.57079632673412561417e+00)-k*6.07710050650619224932e-11;
    double z=r*r;
    double sr=r+r*z*(-1.66666666666666324348e-01+z*(8.33333333332248946124e-03+z*(-1.98412698298579493134e-04
              +z*(2.75573137070700676789e-06+z*(-2.50507602534068634195e-08+z*1.58969099521155010221e-10)))));
    double cr=1.-.5*z+z*z*(4.16666666666666019037e-02+z*(-1.38888888888741095749e-03+z*(2.48015872894767294178e-05
              +z*(-2.75573143513906633035e-07+z*(2.08757232129817482790e-09+z*-1.13596475577881948265e-11)))));
    double q=k-4.*floor(k*0.25);
    double odd=q-2.*floor(q*0.5);
    double s=odd>0.5?cr:sr, c=odd>0.5?sr:cr;
    *sine=q>1.5?-s:s; *cosine=q>2.5?c:(q>0.5?-c:c);
}

/* Each region adds its run: el += cp Re w + sp Im w, ca += gp Re w, fi += fp Re w. */
#define URR_ACCUMULATE el[i]+=cp*wr+sp*wi;ca[i]+=gp*wr;fi[i]+=fp*wr;
#define URR_REGION_ARGS Py_ssize_t a,Py_ssize_t b,const double *restrict es,double er,double invdelta,double y, \
    double cp,double sp,double gp,double fp,double *restrict el,double *restrict ca,double *restrict fi

static void URR_NAME(region1)(URR_REGION_ARGS) URR_TARGET;
static void URR_NAME(region1)(URR_REGION_ARGS) {
    for (Py_ssize_t i=a;i<b;i++) {
        double x=(es[i]-er)*invdelta,tr=y,ti=-x;
        double ur=tr*tr-ti*ti+0.5,ui=2.*tr*ti;
        double nr=tr*0.5641896,ni=ti*0.5641896;
        double inv=1./(ur*ur+ui*ui);
        double wr=(nr*ur+ni*ui)*inv,wi=(ni*ur-nr*ui)*inv;
        URR_ACCUMULATE
    }
}

static void URR_NAME(region2)(URR_REGION_ARGS) URR_TARGET;
static void URR_NAME(region2)(URR_REGION_ARGS) {
    for (Py_ssize_t i=a;i<b;i++) {
        double x=(es[i]-er)*invdelta,tr=y,ti=-x;
        double ur=tr*tr-ti*ti,ui=2.*tr*ti;
        double pr=1.410474+ur*0.5641896,pi=ui*0.5641896;
        double nr=tr*pr-ti*pi,ni=tr*pi+ti*pr;
        double qr=3.+ur,qi=ui;
        double dr=ur*qr-ui*qi+0.75,di=ur*qi+ui*qr;
        double inv=1./(dr*dr+di*di);
        double wr=(nr*dr+ni*di)*inv,wi=(ni*dr-nr*di)*inv;
        URR_ACCUMULATE
    }
}

static void URR_NAME(region3)(URR_REGION_ARGS) URR_TARGET;
static void URR_NAME(region3)(URR_REGION_ARGS) {
    for (Py_ssize_t i=a;i<b;i++) {
        double x=(es[i]-er)*invdelta,tr=y,ti=-x,m;
        double nr=3.778987+tr*0.5642236,ni=ti*0.5642236;
        m=tr*nr-ti*ni;ni=tr*ni+ti*nr;nr=m+11.96482;
        m=tr*nr-ti*ni;ni=tr*ni+ti*nr;nr=m+20.20933;
        m=tr*nr-ti*ni;ni=tr*ni+ti*nr;nr=m+16.4955;
        double dr=6.699398+tr,di=ti;
        m=tr*dr-ti*di;di=tr*di+ti*dr;dr=m+21.69274;
        m=tr*dr-ti*di;di=tr*di+ti*dr;dr=m+39.27121;
        m=tr*dr-ti*di;di=tr*di+ti*dr;dr=m+38.82363;
        m=tr*dr-ti*di;di=tr*di+ti*dr;dr=m+16.4955;
        double inv=1./(dr*dr+di*di);
        double wr=(nr*dr+ni*di)*inv,wi=(ni*dr-nr*di)*inv;
        URR_ACCUMULATE
    }
}

/* Region IV: exp(t^2) minus a rational in u = t^2 (coefficients unrolled so the loop vectorizes). */
#define URR_HORNER(pr,pi,c) m=ur*pr-ui*pi;pi=ur*pi+ui*pr;pr=(c)-m;pi=-pi;
static void URR_NAME(region4)(URR_REGION_ARGS) URR_TARGET;
static void URR_NAME(region4)(URR_REGION_ARGS) {
    for (Py_ssize_t i=a;i<b;i++) {
        double x=(es[i]-er)*invdelta,tr=y,ti=-x,m;
        double ur=tr*tr-ti*ti,ui=2.*tr*ti;
        double nr=0.56419,ni=0.,dr=1.,di=0.;
        URR_HORNER(nr,ni,1.320522) URR_HORNER(nr,ni,35.76683) URR_HORNER(nr,ni,219.0313)
        URR_HORNER(nr,ni,1540.787) URR_HORNER(nr,ni,3321.9905) URR_HORNER(nr,ni,36183.31)
        URR_HORNER(dr,di,1.841439) URR_HORNER(dr,di,61.57037) URR_HORNER(dr,di,364.2191)
        URR_HORNER(dr,di,2186.181) URR_HORNER(dr,di,9022.228) URR_HORNER(dr,di,24322.84)
        URR_HORNER(dr,di,32066.6)
        double magnitude=URR_NAME(kexp)(ur),sine,cosine;URR_NAME(ksincos)(ui,&sine,&cosine);
        double tnr=tr*nr-ti*ni,tni=tr*ni+ti*nr;
        double inv=1./(dr*dr+di*di);
        double wr=magnitude*cosine-(tnr*dr+tni*di)*inv,wi=magnitude*sine-(tni*dr-tnr*di)*inv;
        URR_ACCUMULATE
    }
}
#undef URR_HORNER

/* Adds one level's Doppler-broadened line (delta = 0: its 0 K line) to samples [a, b). */
static void URR_NAME(line)(Py_ssize_t a,Py_ssize_t b,double delta,const double *restrict es,double er,double gt,
        double cel,double sel,double ccap,double cfis,double *restrict el,double *restrict ca,double *restrict fi) URR_TARGET;
static void URR_NAME(line)(Py_ssize_t a,Py_ssize_t b,double delta,const double *restrict es,double er,double gt,
        double cel,double sel,double ccap,double cfis,double *restrict el,double *restrict ca,double *restrict fi) {
    if (!(delta>0)) {
        double i2=2./gt;
        for (Py_ssize_t i=a;i<b;i++) {
            double x=(es[i]-er)*i2,psi=1./(1.+x*x),chi=x*psi;
            el[i]+=cel*psi+sel*chi;ca[i]+=ccap*psi;fi[i]+=cfis*psi;
        }
        return;
    }
    double invdelta=1./delta,y=0.5*gt*invdelta,k=1.7724538509055160273*y;   /* psi = sqrt(pi)/2 xi Re w, xi = 2y */
    double cp=cel*k,sp=sel*k,gp=ccap*k,fp=cfis*k;
    Py_ssize_t i=a;
    while (i<b) {
        double x=(es[i]-er)*invdelta,s=fabs(x)+y;
        int region=s>=15.?1:(s>=5.5?2:(y>=0.195*fabs(x)-0.176?3:4));
        Py_ssize_t j=i+1;
        for (;j<b;j++) {
            double xj=(es[j]-er)*invdelta,sj=fabs(xj)+y;
            int rj=sj>=15.?1:(sj>=5.5?2:(y>=0.195*fabs(xj)-0.176?3:4));
            if (rj!=region) break;
        }
        if (region==1) URR_NAME(region1)(i,j,es,er,invdelta,y,cp,sp,gp,fp,el,ca,fi);
        else if (region==2) URR_NAME(region2)(i,j,es,er,invdelta,y,cp,sp,gp,fp,el,ca,fi);
        else if (region==3) URR_NAME(region3)(i,j,es,er,invdelta,y,cp,sp,gp,fp,el,ca,fi);
        else URR_NAME(region4)(i,j,es,er,invdelta,y,cp,sp,gp,fp,el,ca,fi);
        i=j;
    }
}
#undef URR_ACCUMULATE
#undef URR_REGION_ARGS

/* chi - i psi = C = (G/2) k cot(k z) of a level and all its images, z = e - E + i G/2, k = pi/L, from
 * u = exp(2 i k e): w = u q01, psi = q2 q3 / |w - 1|^2, chi = -2 q2 Im w / |w - 1|^2. */
#define URR_COT \
    double wi=ur[i]*q[1]+ui[i]*q[0],dr=ur[i]*q[0]-ui[i]*q[1]-1.,c=q[2]/(dr*dr+wi*wi),psi=c*q[3],chi=-2.*c*wi;
/* A level's tail on samples [a, b): at 0 K into sum and, if curved, the coefficient of delta^2, C (k^2 + (C/(G/2))^2) / 2,
 * into curve (elastic, capture, fission in rows of ns). */
static void URR_NAME(tail)(Py_ssize_t a,Py_ssize_t b,Py_ssize_t ns,int curved,int fissile,const double *restrict ur,
        const double *restrict ui,const double *q,double k,double gt,double cel,double sel,double ccap,double cfis,
        double *restrict sum,double *restrict curve) URR_TARGET;
static void URR_NAME(tail)(Py_ssize_t a,Py_ssize_t b,Py_ssize_t ns,int curved,int fissile,const double *restrict ur,
        const double *restrict ui,const double *q,double k,double gt,double cel,double sel,double ccap,double cfis,
        double *restrict sum,double *restrict curve) {
    double half=.5*k*k,g=2./(gt*gt);
    if (!curved) {
        for (Py_ssize_t i=a;i<b;i++) {URR_COT sum[i]+=cel*psi+sel*chi;sum[ns+i]+=ccap*psi;}
        if (fissile) for (Py_ssize_t i=a;i<b;i++) {URR_COT (void)chi;sum[2*ns+i]+=cfis*psi;}
        return;
    }
#define URR_CURVE double p=half+g*(chi*chi-psi*psi),t=2.*g*chi*psi,psi2=psi*p+chi*t,chi2=chi*p-psi*t;
    for (Py_ssize_t i=a;i<b;i++) {
        URR_COT URR_CURVE
        sum[i]+=cel*psi+sel*chi;sum[ns+i]+=ccap*psi;curve[i]+=cel*psi2+sel*chi2;curve[ns+i]+=ccap*psi2;
    }
    if (fissile) for (Py_ssize_t i=a;i<b;i++) {
        URR_COT URR_CURVE
        (void)chi2;sum[2*ns+i]+=cfis*psi;curve[2*ns+i]+=cfis*psi2;
    }
#undef URR_CURVE
}

/* The other images of a level near one of them: (G/2)(k cot(k z) - 1/z), by its series where k z is small (the first
 * term left out is below 1e-11 of the sum). */
static void URR_NAME(images)(Py_ssize_t a,Py_ssize_t b,Py_ssize_t ns,int series,const double *restrict es,const double *restrict ur,
        const double *restrict ui,const double *q,double er,double k,double gt,double cel,double sel,double ccap,double cfis,
        double *restrict sum) URR_TARGET;
static void URR_NAME(images)(Py_ssize_t a,Py_ssize_t b,Py_ssize_t ns,int series,const double *restrict es,const double *restrict ur,
        const double *restrict ui,const double *q,double er,double k,double gt,double cel,double sel,double ccap,double cfis,
        double *restrict sum) {
    double h=.5*gt;
    if (series) {
        double v=k*h;
        for (Py_ssize_t i=a;i<b;i++) {
            double u=k*(es[i]-er),tr=u*u-v*v,ti=2.*u*v,sr=2./93555,si=0.,m;
#define URR_HORNER(c) m=sr*tr-si*ti+(c);si=sr*ti+si*tr;sr=m;
            URR_HORNER(1./4725) URR_HORNER(2./945) URR_HORNER(1./45) URR_HORNER(1./3)
#undef URR_HORNER
            double chi=-v*(u*sr-v*si),psi=v*(u*si+v*sr);
            sum[i]+=cel*psi+sel*chi;sum[ns+i]+=ccap*psi;sum[2*ns+i]+=cfis*psi;
        }
        return;
    }
    for (Py_ssize_t i=a;i<b;i++) {
        URR_COT
        double x=es[i]-er,d=h/(x*x+h*h);
        psi-=h*d;chi-=x*d;
        sum[i]+=cel*psi+sel*chi;sum[ns+i]+=ccap*psi;sum[2*ns+i]+=cfis*psi;
    }
}
#undef URR_COT

/* The Fourier coefficients of a ring's 0 K sum: C = -i (G/2) k (1 + 2 sum_n exp(2 i n k z)), mode n = 1..modes in s
 * (elastic, capture, fission, real and imaginary) and the mean in mean. work holds 8 rows of nr rounded up to 4. */
static void URR_NAME(structure)(Py_ssize_t nr,Py_ssize_t modes,double k,const double *restrict lv,const double *restrict gt,
        const double *cel,const double *sel,const double *ccap,const double *cfis,double *restrict work,double *restrict s,double *mean) URR_TARGET;
static void URR_NAME(structure)(Py_ssize_t nr,Py_ssize_t modes,double k,const double *restrict lv,const double *restrict gt,
        const double *cel,const double *sel,const double *ccap,const double *cfis,double *restrict work,double *restrict s,double *mean) {
    Py_ssize_t m=(nr+3)/4*4;
    double *restrict pr=work,*restrict pi=work+m,*restrict wr=work+2*m,*restrict wi=work+3*m;
    double *restrict a=work+4*m,*restrict b=work+5*m,*restrict c=work+6*m,*restrict f=work+7*m;
    mean[0]=mean[1]=mean[2]=0.;
    for (Py_ssize_t r=0;r<m;r++) {
        int in=r<nr;double h=in?gt[r]*k:0.;
        pr[r]=in?lv[4*r]:0.;pi[r]=in?lv[4*r+1]:0.;wr[r]=1.;wi[r]=0.;
        a[r]=in?h*cel[r]:0.;b[r]=in?-h*sel[r]:0.;c[r]=in?h*ccap[r]:0.;f[r]=in?h*cfis[r]:0.;
        mean[0]+=.5*a[r];mean[1]+=.5*c[r];mean[2]+=.5*f[r];
    }
    for (Py_ssize_t n=0;n<modes;n++) {
        for (Py_ssize_t r=0;r<m;r++) {
            double x=wr[r]*pr[r]-wi[r]*pi[r],y=wr[r]*pi[r]+wi[r]*pr[r];
            wr[r]=x;wi[r]=y;
        }
        double t[6][4]={{0.}};
        for (Py_ssize_t r=0;r<m;r+=4) for (int j=0;j<4;j++) {
            double x=wr[r+j],y=wi[r+j];
            t[0][j]+=a[r+j]*x-b[r+j]*y;t[1][j]+=a[r+j]*y+b[r+j]*x;
            t[2][j]+=c[r+j]*x;t[3][j]+=c[r+j]*y;t[4][j]+=f[r+j]*x;t[5][j]+=f[r+j]*y;
        }
        for (int i=0;i<6;i++) s[6*n+i]=(t[i][0]+t[i][1])+(t[i][2]+t[i][3]);
    }
}

/* The ring's sum heated at delta from those coefficients, mode n times exp(-(n k delta)^2), into out (rows of ns). */
#define URR_LANES 64
static void URR_NAME(series)(Py_ssize_t ns,Py_ssize_t modes,int fissile,double k,double delta,const double *restrict ur,
        const double *restrict ui,const double *restrict s,const double *mean,double *restrict out) URR_TARGET;
static void URR_NAME(series)(Py_ssize_t ns,Py_ssize_t modes,int fissile,double k,double delta,const double *restrict ur,
        const double *restrict ui,const double *restrict s,const double *mean,double *restrict out) {
    for (Py_ssize_t a=0;a<ns;a+=URR_LANES) {
        Py_ssize_t m=ns-a<URR_LANES?ns-a:URR_LANES;
        double c[URR_LANES]={0.},d[URR_LANES]={0.},v[6][URR_LANES]={{0.}};
        memcpy(c,ur+a,sizeof(double)*(size_t)m);memcpy(d,ui+a,sizeof(double)*(size_t)m);
        for (Py_ssize_t n=modes;n>=1;n--) {
            double g=(double)n*k*delta,damp=exp(-g*g);
            for (int q=0;q<(fissile?3:2);q++) {
                double *restrict x=v[2*q],*restrict y=v[2*q+1],sr=damp*s[6*(n-1)+2*q],si=damp*s[6*(n-1)+2*q+1];
                for (int i=0;i<URR_LANES;i++) {
                    double t=x[i]+sr,w=y[i]+si;
                    x[i]=t*c[i]-w*d[i];y[i]=t*d[i]+w*c[i];
                }
            }
        }
        for (int q=0;q<3;q++) for (Py_ssize_t i=0;i<m;i++) out[q*ns+a+i]=mean[q]+v[2*q][i];
    }
}
#undef URR_LANES

#ifdef URR_VECTORS
/* Eigenvalues of 4 or 8 symmetric tridiagonal matrices at once, a matrix per vector lane: urr_ql's
 * steps, each lane with its own shift and first unreduced row, so no lane's result depends on the
 * others. d and e hold row i of group g at [g*n + i]; two groups interleave because each step of one
 * waits for the last. Returns 0, or -1 without convergence. */
typedef struct {rm_v4d sigma,c,s,gamma,p;} URR_NAME(ql_state);
#define URR_SELECT(m,a,b) ((rm_v4d)(((rm_v4i)(a)&(m))|((rm_v4i)(b)&~(m))))
#define URR_QL_STEP(q,d,e,STORE) { \
    rm_v4d bb=e[i],r=q.p+bb,inv=1./(r*q.p),c=q.p*q.p*inv,s=bb*q.p*inv,alpha=d[i]; \
    rm_v4i tiny=r*q.p<1e-280;int any=(tiny[0]|tiny[1]|tiny[2]|tiny[3])!=0; \
    if (any) {c=URR_SELECT(tiny,0.*r,c);s=URR_SELECT(tiny,0.*r+1.,s);} \
    rm_v4d gamma=c*(alpha-q.sigma)-s*q.gamma,below=q.gamma+(alpha-gamma),p=gamma*gamma*r*r*inv,off=q.s*r; \
    if (any) p=URR_SELECT(tiny,q.c*bb,p); \
    STORE }
#define URR_QL_ALL(q,d,e) URR_QL_STEP(q,d,e,if (i!=n-2) e[i+1]=off;d[i+1]=below;q.c=c;q.s=s;q.gamma=gamma;q.p=p;)
static int URR_NAME(ql_lanes)(Py_ssize_t n,int groups,rm_v4u *dd,rm_v4u *ee) URR_TARGET;
static int URR_NAME(ql_lanes)(Py_ssize_t n,int groups,rm_v4u *dd,rm_v4u *ee) {
    Py_ssize_t first[2][4]={{0}},lo[2]={0},hi[2]={0};int on[2]={1,groups>1};
    URR_NAME(ql_state) state[2];
    for (Py_ssize_t sweep=0;sweep<=30*n;sweep++) {
        Py_ssize_t top=0;
        for (int g=0;g<groups;g++) {
            if (!on[g]) continue;
            rm_v4u *d=dd+g*n,*e=ee+g*n;
            rm_v4d sigma;
            lo[g]=n;hi[g]=0;
            for (int j=0;j<4;j++) {
                Py_ssize_t l=first[g][j];
                while (l<n-1 && e[l][j]<=QL_EPS2*fabs(d[l][j]*d[l+1][j])) {e[l][j]=0.;l++;}
                first[g][j]=l;
                if (l>=n-1) {sigma[j]=0.;hi[g]=n-1;continue;}
                sigma[j]=ql_shift(d[l][j],d[l+1][j],e[l][j]);
                if (l<lo[g]) lo[g]=l;
                if (l>hi[g]) hi[g]=l;
            }
            if (lo[g]==n) {on[g]=0;continue;}
            if (hi[g]>top) top=hi[g];
            state[g].sigma=sigma;state[g].c=0.*sigma+1.;state[g].s=0.*sigma;
            state[g].gamma=d[n-1]-sigma;state[g].p=state[g].gamma*state[g].gamma;
        }
        if (!on[0] && !on[1]) return 0;
        Py_ssize_t i=n-2;
        if (on[0] && on[1]) {
            URR_NAME(ql_state) a=state[0],b=state[1];
            rm_v4u *d0=dd,*e0=ee,*d1=dd+n,*e1=ee+n;
            for (;i>=top;i--) {URR_QL_ALL(a,d0,e0) URR_QL_ALL(b,d1,e1)}
            state[0]=a;state[1]=b;
        }
        Py_ssize_t from=i;
        for (int g=0;g<groups;g++) {
            if (!on[g]) continue;
            rm_v4u *d=dd+g*n,*e=ee+g*n;
            URR_NAME(ql_state) q=state[g];
            for (i=from;i>=hi[g];i--) URR_QL_ALL(q,d,e)
            for (;i>=lo[g];i--) {
                rm_v4i in;
                for (int j=0;j<4;j++) in[j]=first[g][j]<=i?-1:0;
                URR_QL_STEP(q,d,e,if (i!=n-2) e[i+1]=URR_SELECT(in,off,e[i+1]);d[i+1]=URR_SELECT(in,below,d[i+1]);
                    q.c=URR_SELECT(in,c,q.c);q.s=URR_SELECT(in,s,q.s);q.gamma=URR_SELECT(in,gamma,q.gamma);q.p=URR_SELECT(in,p,q.p);)
            }
            for (int j=0;j<4;j++) {
                Py_ssize_t l=first[g][j];
                if (l<n-1) {e[l][j]=q.s[j]*q.p[j];d[l][j]=q.sigma[j]+q.gamma[j];}
            }
        }
    }
    return -1;
}
#undef URR_QL_ALL
#undef URR_QL_STEP
#undef URR_SELECT
#endif
