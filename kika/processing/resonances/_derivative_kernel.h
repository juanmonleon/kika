/* Derivatives of the resolved cross sections with respect to the listed
 * parameters, one energy at a time with the levels in arrays; the formulas are
 * those of parameter_derivatives.py. Included once per instruction set:
 * DER_NAME(x) names this copy's functions and DER_TARGET is its target. */

#ifndef DER_COMMON
#define DER_COMMON
/* The columns of one kind of parameter: value[level[k]] goes to out[column[k]]. */
typedef struct {Py_ssize_t count,*level,*column;} der_columns;

typedef struct {
    Py_ssize_t ne,n,c,entrance_count,reactions,columns,radius;
    Py_ssize_t entrance[RM_MAX_CHANNELS],reaction[RM_MAX_CHANNELS];
    const double *energy,*factor,*boundary,*p,*sine,*cosine,*phase_slope,*shift;   /* per energy */
    const double *er,*half,*capture_sign,*a,*energy_slope,*width_slope;            /* per level */
    const der_columns *to;double **out,*values,*total;unsigned char *status;
} der_r_matrix;

typedef struct {
    Py_ssize_t ne,n,l,stride,columns,radius;double per_energy,per_radius;
    const double *energy,*factor,*p,*open,*z,*sin2,*sin_double,*cos_double,*phase_slope,*s_slope,*shift;
    const double *er,*neutron,*capture,*fission,*competitive,*inverse_p,*squared,*pi_ref,*slope,*shift_ref,*px_slope;
    const der_columns *to;double **out,*values;unsigned char *status;
} der_breit_wigner;

static rm_complex der_z(double r,double i) {rm_complex z={r,i};return z;}
static rm_complex der_conj(rm_complex a) {return der_z(a.r,-a.i);}
static rm_complex der_scale(double x,rm_complex a) {return der_z(x*a.r,x*a.i);}
static rm_complex der_add(rm_complex a,double x,rm_complex b) {return der_z(a.r+x*b.r,a.i+x*b.i);}

/* Inverse in place, with partial pivoting; 0 for a singular matrix. */
static int der_invert(rm_complex m[RM_MAX_CHANNELS][RM_MAX_CHANNELS],Py_ssize_t c) {
    Py_ssize_t from[RM_MAX_CHANNELS];
    for (Py_ssize_t k=0;k<c;k++) {
        Py_ssize_t best=k;
        for (Py_ssize_t a=k+1;a<c;a++) if (hypot(m[a][k].r,m[a][k].i)>hypot(m[best][k].r,m[best][k].i)) best=a;
        from[k]=best;
        if (best!=k) for (Py_ssize_t b=0;b<c;b++) {rm_complex s=m[k][b];m[k][b]=m[best][b];m[best][b]=s;}
        if (!(hypot(m[k][k].r,m[k][k].i)>0.)) return 0;
        const rm_complex pivot=rm_div(der_z(1.,0.),m[k][k]);
        m[k][k]=der_z(1.,0.);
        for (Py_ssize_t b=0;b<c;b++) m[k][b]=rm_mul(m[k][b],pivot);
        for (Py_ssize_t a=0;a<c;a++) if (a!=k) {
            const rm_complex by=m[a][k];m[a][k]=der_z(0.,0.);
            for (Py_ssize_t b=0;b<c;b++) m[a][b]=der_add(m[a][b],-1.,rm_mul(by,m[k][b]));
        }
    }
    for (Py_ssize_t k=c-1;k>=0;k--) if (from[k]!=k) for (Py_ssize_t a=0;a<c;a++) {
        rm_complex s=m[a][k];m[a][k]=m[a][from[k]];m[a][from[k]]=s;
    }
    return 1;
}
#endif

/* Sum over the levels in four lanes, so that the compiler vectorizes it. */
#define DER_SUM(result,count,term) do { \
    double lane_[4]={0.,0.,0.,0.};Py_ssize_t k=0; \
    for (;k+4<=(count);k+=4) { \
        double part_[4]; \
        {const Py_ssize_t l=k;part_[0]=(term);} {const Py_ssize_t l=k+1;part_[1]=(term);} \
        {const Py_ssize_t l=k+2;part_[2]=(term);} {const Py_ssize_t l=k+3;part_[3]=(term);} \
        for (int q_=0;q_<4;q_++) lane_[q_]+=part_[q_]; \
    } \
    for (;k<(count);k++) {const Py_ssize_t l=k;lane_[0]+=(term);} \
    (result)=(lane_[0]+lane_[1])+(lane_[2]+lane_[3]); \
} while (0)

DER_TARGET static void DER_NAME(scatter)(const der_columns *to,const double *__restrict value,double *__restrict out) {
    const Py_ssize_t *__restrict level=to->level,*__restrict column=to->column;
    for (Py_ssize_t k=0;k<to->count;k++) out[column[k]]+=value[level[k]];
}

DER_TARGET static void DER_NAME(r_matrix_run)(void *context,Py_ssize_t lo,Py_ssize_t hi) {
    const der_r_matrix *j=(const der_r_matrix *)context;
    const Py_ssize_t n=j->n,c=j->c;
    double *work=(double *)malloc(sizeof(double)*(size_t)(n*(2*c+10)+1));
    if (work==NULL) {j->status[lo]=1;return;}
    double *__restrict ir=work,*__restrict ii=ir+n,*__restrict qr=ii+n,*__restrict qi=qr+n,*__restrict sr=qi+n,
           *__restrict si=sr+n,*__restrict de=si+n,*__restrict dg=de+n,*__restrict da=dg+n,*__restrict scaled=da+n,
           *__restrict beta=scaled+n;
    const double *__restrict er=j->er,*__restrict half=j->half;
    for (Py_ssize_t i=lo;i<hi;i++) {
        const double energy=j->energy[i],*lr=j->boundary+i*c,*p=j->p+i*c;
        rm_complex L[RM_MAX_CHANNELS],m[RM_MAX_CHANNELS][RM_MAX_CHANNELS];
        for (Py_ssize_t a=0;a<c;a++) L[a]=der_z(lr[a],p[a]);
        for (Py_ssize_t l=0;l<n;l++) scaled[l]=0.;
        for (Py_ssize_t a=0;a<c;a++) {
            const double *__restrict amp=j->a+a*n;const double size=hypot(L[a].r,L[a].i);
            for (Py_ssize_t l=0;l<n;l++) scaled[l]+=size*amp[l]*amp[l];
        }
        for (Py_ssize_t l=0;l<n;l++) {
            double dr=er[l]-energy,inverse=1./(dr*dr+half[l]*half[l]);
            ir[l]=dr*inverse;ii[l]=half[l]*inverse;scaled[l]=scaled[l]*scaled[l]*inverse;
        }
        Py_ssize_t top=0;
        for (Py_ssize_t l=1;l<n;l++) if (scaled[l]>scaled[top]) top=l;
        const rm_complex d_top=der_z(er[top]-energy,-half[top]);
        ir[top]=ii[top]=0.;
        /* The levels other than the nearest one, whose own pole is then added exactly. */
        for (Py_ssize_t a=0;a<c;a++) for (Py_ssize_t b=a;b<c;b++) {
            const double *__restrict x=j->a+a*n,*__restrict y=j->a+b*n;double re,im;
            DER_SUM(re,n,ir[l]*x[l]*y[l]);DER_SUM(im,n,ii[l]*x[l]*y[l]);
            m[a][b]=m[b][a]=der_z(re,im);
        }
        for (Py_ssize_t a=0;a<c;a++) for (Py_ssize_t b=0;b<c;b++) {
            m[a][b]=rm_mul(m[a][b],L[b]);m[a][b]=der_z((a==b)-m[a][b].r,-m[a][b].i);
        }
        if (!der_invert(m,c)) {j->status[i]=1;continue;}
        rm_complex v[RM_MAX_CHANNELS],left[RM_MAX_CHANNELS],beta_top[RM_MAX_CHANNELS],dressed=d_top;
        for (Py_ssize_t a=0;a<c;a++) {
            v[a]=left[a]=der_z(0.,0.);
            for (Py_ssize_t b=0;b<c;b++) {
                v[a]=der_add(v[a],1.,der_scale(j->a[b*n+top],m[a][b]));
                left[a]=der_add(left[a],j->a[b*n+top],rm_mul(L[b],m[b][a]));
            }
        }
        for (Py_ssize_t a=0;a<c;a++) dressed=der_add(dressed,-j->a[a*n+top],rm_mul(L[a],v[a]));
        for (Py_ssize_t a=0;a<c;a++) beta_top[a]=rm_div(v[a],dressed);
        if (c==1) m[0][0]=rm_mul(m[0][0],rm_div(d_top,dressed));
        else for (Py_ssize_t a=0;a<c;a++) for (Py_ssize_t b=0;b<c;b++) m[a][b]=der_add(m[a][b],1.,rm_mul(beta_top[a],left[b]));
        for (Py_ssize_t a=0;a<c;a++) {
            double *__restrict br=beta+2*a*n,*__restrict bi=br+n;
            for (Py_ssize_t l=0;l<n;l++) br[l]=bi[l]=0.;
            for (Py_ssize_t b=0;b<c;b++) {
                const double *__restrict amp=j->a+b*n;const double re=m[a][b].r,im=m[a][b].i;
                for (Py_ssize_t l=0;l<n;l++) {br[l]+=re*amp[l];bi[l]+=im*amp[l];}
            }
            for (Py_ssize_t l=0;l<n;l++) {
                double re=br[l]*ir[l]-bi[l]*ii[l],im=br[l]*ii[l]+bi[l]*ir[l];
                br[l]=re;bi[l]=im;
            }
            br[top]=beta_top[a].r;bi[top]=beta_top[a].i;
        }
        const double f=j->factor[i];
        for (Py_ssize_t at=0;at<j->entrance_count;at++) {
            const Py_ssize_t e=j->entrance[at];
            const double *__restrict br=beta+2*e*n,*__restrict bi=br+n,*__restrict entrance=j->a+e*n;
            rm_complex w[RM_MAX_CHANNELS],h[RM_MAX_CHANNELS],u[RM_MAX_CHANNELS],last=der_scale(half[top],der_conj(beta_top[e]));
            for (Py_ssize_t a=0;a<c;a++) {
                const double *__restrict xr=beta+2*a*n,*__restrict xi=xr+n,*__restrict amp=j->a+a*n;double re,im;
                DER_SUM(re,n,xr[l]*entrance[l]);DER_SUM(im,n,xi[l]*entrance[l]);w[a]=der_z(re,im);
                DER_SUM(re,n,half[l]*(xr[l]*br[l]+xi[l]*bi[l]));
                DER_SUM(im,n,half[l]*(xi[l]*br[l]-xr[l]*bi[l]));h[a]=der_z(re,im);
                u[a]=rm_mul(L[a],h[a]);
                DER_SUM(re,n,half[l]*(ir[l]*br[l]+ii[l]*bi[l])*amp[l]);
                DER_SUM(im,n,half[l]*(ii[l]*br[l]-ir[l]*bi[l])*amp[l]);last=der_add(last,1.,rm_mul(left[a],der_z(re,im)));
            }
            for (Py_ssize_t l=0;l<n;l++) {qr[l]=half[l]*br[l];qi[l]=-half[l]*bi[l];}
            for (Py_ssize_t a=0;a<c;a++) {
                const double *__restrict amp=j->a+a*n;const double re=u[a].r,im=u[a].i;
                for (Py_ssize_t l=0;l<n;l++) {qr[l]+=re*amp[l];qi[l]+=im*amp[l];}
            }
            for (Py_ssize_t l=0;l<n;l++) {
                double re=qr[l]*ir[l]-qi[l]*ii[l],im=qr[l]*ii[l]+qi[l]*ir[l];
                qr[l]=re;qi[l]=im;
            }
            last=rm_div(last,dressed);qr[top]=last.r;qi[top]=last.i;
            const double pn=p[e],sine=j->sine[i*c+e],cosine=j->cosine[i*c+e];
            const rm_complex turn=der_z(cosine,-sine),turned=der_scale(pn,rm_mul(turn,w[e])),alpha=der_z(sine-turned.r,-turned.i);
            rm_complex weight[RM_MAX_CHANNELS];
            for (Py_ssize_t a=0;a<c;a++) {
                double size=w[a].r*w[a].r+w[a].i*w[a].i;
                weight[a]=der_scale(2.*f*pn*p[a],der_conj(w[a]));
                if (a==e) {
                    size=alpha.r*alpha.r+alpha.i*alpha.i;
                    weight[a]=der_scale(-2.*f*pn,rm_mul(der_conj(alpha),turn));
                }
                j->values[j->reaction[a]*j->ne+i]+=a==e?f*size:f*pn*p[a]*size;
            }
            j->values[j->ne+i]+=f*pn*h[e].r;
            j->total[i]+=f*(sine*sine+rm_mul(turn,turned).i);
            for (Py_ssize_t r=0;r<j->reactions;r++) {
                double *out=j->out[r]+i*j->columns;
                rm_complex k[RM_MAX_CHANNELS];const double *__restrict xr,*__restrict xi;
                const double capture=2.*f*pn;double kept=0.,on_s=1.;
                if (r==1) {
                    for (Py_ssize_t l=0;l<n;l++) {
                        double re=br[l]*qr[l]-bi[l]*qi[l],im=br[l]*qi[l]+bi[l]*qr[l];
                        de[l]=-capture*re;dg[l]=capture*(.25*(br[l]*br[l]+bi[l]*bi[l])-.5*im);
                    }
                    for (Py_ssize_t a=0;a<c;a++) k[a]=der_scale(capture,u[a]);
                    on_s=capture;xr=qr;xi=qi;
                } else {
                    int found=0;
                    for (Py_ssize_t a=0;a<c;a++) k[a]=der_z(0.,0.);
                    for (Py_ssize_t l=0;l<n;l++) sr[l]=si[l]=0.;
                    for (Py_ssize_t b=0;b<c;b++) if (j->reaction[b]==r) {
                        const double *__restrict yr=beta+2*b*n,*__restrict yi=yr+n;
                        const double re=weight[b].r,im=weight[b].i;found=1;
                        for (Py_ssize_t l=0;l<n;l++) {sr[l]+=re*yr[l]-im*yi[l];si[l]+=re*yi[l]+im*yr[l];}
                        for (Py_ssize_t a=0;a<c;a++) k[a]=der_add(k[a],1.,rm_mul(weight[b],m[b][a]));
                    }
                    if (!found) continue;
                    for (Py_ssize_t l=0;l<n;l++) {
                        de[l]=-(br[l]*sr[l]-bi[l]*si[l]);dg[l]=-.5*(br[l]*si[l]+bi[l]*sr[l]);
                    }
                    xr=sr;xi=si;
                }
                for (Py_ssize_t l=0;l<n;l++) dg[l]*=j->capture_sign[l];
                DER_NAME(scatter)(&j->to[1],dg,out);
                for (Py_ssize_t a=0;a<c;a++) {
                    const double kr=k[a].r,ki=k[a].i,mr=on_s*m[e][a].r,mi=on_s*m[e][a].i;
                    const double *__restrict bend=j->energy_slope+a*n,*__restrict slope=j->width_slope+a*n;
                    for (Py_ssize_t l=0;l<n;l++) {
                        double value=(kr*br[l]-ki*bi[l])+(mr*xr[l]-mi*xi[l]);
                        de[l]+=value*bend[l];da[l]=value;
                    }
                    if (j->shift!=NULL && a==e) {
                        const double *__restrict shift=j->shift+i*n;double moved;
                        DER_SUM(moved,n,da[l]*entrance[l]*shift[l]);kept+=moved;
                    }
                    for (Py_ssize_t l=0;l<n;l++) da[l]*=slope[l];
                    DER_NAME(scatter)(&j->to[2+a],da,out);
                }
                DER_NAME(scatter)(&j->to[0],de,out);
                if (j->radius>=0) {
                    if (r==0) kept+=2.*f*rm_mul(der_conj(alpha),der_z(cosine-turned.i,turned.r)).r*j->phase_slope[i];
                    out[j->radius]+=kept;
                }
            }
        }
    }
    free(work);
}

/* The levels of one (L, J) of a multilevel Breit-Wigner block. */
DER_TARGET static void DER_NAME(breit_wigner_run)(void *context,Py_ssize_t lo,Py_ssize_t hi) {
    const der_breit_wigner *j=(const der_breit_wigner *)context;
    const Py_ssize_t n=j->n;
    double *work=(double *)malloc(sizeof(double)*(size_t)(n*10+1));
    if (work==NULL) {j->status[lo]=1;return;}
    double *__restrict gn=work,*__restrict width=gn+n,*__restrict delta=width+n,*__restrict inverse=delta+n,*__restrict x=inverse+n,
           *__restrict shift=x+n,*__restrict de=shift+n,*__restrict dc=de+n,*__restrict df=dc+n,
           *__restrict gx=df+n;
    const double *__restrict er=j->er,*__restrict GN=j->neutron,*__restrict GG=j->capture,*__restrict GF=j->fission,
                 *__restrict GX=j->competitive,*__restrict over=j->inverse_p,*__restrict zr=j->squared,
                 *__restrict pi=j->pi_ref,*__restrict slope=j->slope,*__restrict turn=j->shift_ref,*__restrict px=j->px_slope;
    for (Py_ssize_t i=lo;i<hi;i++) {
        const double energy=j->energy[i],p=j->p[i],open=j->open[i],z=j->z[i],f=j->factor[i];
        if (j->l==0) for (Py_ssize_t l=0;l<n;l++) shift[l]=0.;
        else if (j->l==1) for (Py_ssize_t l=0;l<n;l++) shift[l]=j->per_energy*(er[l]<0?-er[l]-energy:er[l]-energy)/(1.+zr[l])/(1.+z);
        else if (j->l==2) for (Py_ssize_t l=0;l<n;l++)
            shift[l]=3.*j->per_energy*(er[l]<0?-er[l]-energy:er[l]-energy)*(zr[l]*z+6.*(zr[l]+z)+9.)
                /((zr[l]*zr[l]+3.*zr[l]+9.)*(z*z+3.*z+9.));
        else for (Py_ssize_t l=0;l<n;l++) shift[l]=j->shift[i*j->stride+l];
        for (Py_ssize_t l=0;l<n;l++) {
            gn[l]=p*over[l]*GN[l];gx[l]=open*GX[l];
            width[l]=gn[l]+GG[l]+GF[l]+gx[l];
            delta[l]=energy-er[l]-.5*GN[l]*shift[l]*over[l];
            inverse[l]=1./(delta[l]*delta[l]+.25*width[l]*width[l]);
            x[l]=gn[l]*inverse[l];
        }
        double absorbed,dispersed,captured,fissioned;
        DER_SUM(absorbed,n,x[l]*width[l]);DER_SUM(dispersed,n,x[l]*delta[l]);
        DER_SUM(captured,n,x[l]*GG[l]);DER_SUM(fissioned,n,x[l]*GF[l]);
        const double real=2.*j->sin2[i]-.5*absorbed,imaginary=j->sin_double[i]+dispersed;
        j->values[i]+=f*(real*real+imaginary*imaginary-4.*j->sin2[i]);
        j->values[j->ne+i]+=f*captured;j->values[2*j->ne+i]+=f*fissioned;
        const double r2=2.*f*real,i2=2.*f*imaginary;
        const double s_slope=j->s_slope[i],per_radius=j->per_radius;
        double radius[3]={0.,0.,0.};
        /* dx is the change of x; the elastic, capture and fission changes follow from it. */
#define DER_ELASTIC(dx,d_delta,d_width) (r2*(-.5*((dx)*width[l]+x[l]*(d_width)))+i2*((dx)*delta[l]+x[l]*(d_delta)))
        for (int kind=0;kind<(per_radius!=0.?5:4);kind++) {
            if (kind<4 && !j->to[kind].count) continue;
            if (kind==0) for (Py_ssize_t l=0;l<n;l++) {
                double d_gn=-gn[l]*slope[l],d_width=d_gn-gx[l]*px[l];
                double d_delta=-1.-GN[l]*(turn[l]-shift[l]*pi[l])*over[l]*.25/er[l];
                double dx=(d_gn-x[l]*(2.*delta[l]*d_delta+.5*width[l]*d_width))*inverse[l];
                de[l]=DER_ELASTIC(dx,d_delta,d_width);dc[l]=f*dx*GG[l];df[l]=f*dx*GF[l];
            } else if (kind==1) for (Py_ssize_t l=0;l<n;l++) {
                double d_gn=p*over[l],d_delta=-.5*shift[l]*over[l];
                double dx=(d_gn-x[l]*(2.*delta[l]*d_delta+.5*width[l]*d_gn))*inverse[l];
                de[l]=DER_ELASTIC(dx,d_delta,d_gn);dc[l]=f*dx*GG[l];df[l]=f*dx*GF[l];
            } else if (kind<4) {
                const double onto_capture=kind==2?f:0.,onto_fission=kind==3?f:0.;
                for (Py_ssize_t l=0;l<n;l++) {
                    double dx=-.5*x[l]*width[l]*inverse[l];
                    de[l]=DER_ELASTIC(dx,0.,1.);
                    dc[l]=f*dx*GG[l]+onto_capture*x[l];df[l]=f*dx*GF[l]+onto_fission*x[l];
                }
            } else {
                for (Py_ssize_t l=0;l<n;l++) {
                    double d_gn=2.*gn[l]*shift[l]*per_radius;
                    double d_delta=-GN[l]*((turn[l]-s_slope)-shift[l]*pi[l])*.5*over[l]*per_radius;
                    double dx=(d_gn-x[l]*(2.*delta[l]*d_delta+.5*width[l]*d_gn))*inverse[l];
                    de[l]=DER_ELASTIC(dx,d_delta,d_gn);dc[l]=f*dx*GG[l];df[l]=f*dx*GF[l];
                }
                DER_SUM(radius[0],n,de[l]);DER_SUM(radius[1],n,dc[l]);DER_SUM(radius[2],n,df[l]);
                continue;
            }
            DER_NAME(scatter)(&j->to[kind],de,j->out[0]+i*j->columns);
            DER_NAME(scatter)(&j->to[kind],dc,j->out[1]+i*j->columns);
            DER_NAME(scatter)(&j->to[kind],df,j->out[2]+i*j->columns);
        }
#undef DER_ELASTIC
        if (j->radius>=0) {
            radius[0]+=4.*f*(j->sin_double[i]*real+j->cos_double[i]*imaginary-j->sin_double[i])*j->phase_slope[i];
            for (int r=0;r<3;r++) j->out[r][i*j->columns+j->radius]+=radius[r];
        }
    }
    free(work);
}
#undef DER_SUM
