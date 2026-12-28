// SA for binary-field OPI (max #points with H_y Q(y) in quadric). usage: opi_sa inst.bin secs seed out.txt [init.txt]
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
int m, nv, b; uint16_t *D; uint8_t *F;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint64_t rs=0x9E3779B97F4A7C15ull; static inline uint64_t rnd(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return rs;}
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"rb"); int hdr[3]; if(fread(hdr,4,3,f)!=3) return 1; m=hdr[0]; nv=hdr[1]; b=hdr[2];
  D=malloc((size_t)m*nv*2); if(fread(D,2,(size_t)m*nv,f)!=(size_t)m*nv) return 1; F=malloc(1<<b); if(fread(F,1,1<<b,f)!=(size_t)(1<<b)) return 1; fclose(f);
  // transpose D to [nv][m] for cache
  uint16_t *DT=malloc((size_t)m*nv*2); for(int i=0;i<m;i++) for(int k=0;k<nv;k++) DT[(size_t)k*m+i]=D[(size_t)i*nv+k];
  double secs=atof(argv[2]); rs^=(uint64_t)atoll(argv[3])*0xD1B54A32D192ED03ull; for(int i=0;i<20;i++) rnd();
  uint8_t *u=calloc(nv,1); uint16_t *x=calloc(m,2);
  if(argc>5){ FILE*g=fopen(argv[5],"r"); for(int k=0;k<nv;k++){int v; if(fscanf(g,"%d",&v)!=1) break; u[k]=v;} fclose(g); }
  else for(int k=0;k<nv;k++) u[k]=rnd()&1;
  for(int k=0;k<nv;k++) if(u[k]){ uint16_t*d=DT+(size_t)k*m; for(int i=0;i<m;i++) x[i]^=d[i]; }
  int cur=0; for(int i=0;i<m;i++) cur+=F[x[i]];
  int best=cur; uint8_t*bu=malloc(nv); memcpy(bu,u,nv);
  double t0=now(),T0=argc>6?atof(argv[6]):2.0,T1=0.3; long it=0;
  fprintf(stderr,"init %d\n",cur);
  while(1){
    double el=now()-t0; if(el>secs) break;
    double T=T0*pow(T1/T0,el/secs);
    for(int rep=0;rep<256;rep++){
      it++;
      int k=rnd()%nv; uint16_t*d=DT+(size_t)k*m; int delta=0;
      for(int i=0;i<m;i++) delta+=F[x[i]^d[i]]-F[x[i]];
      if(delta>=0 || (rnd()%100000)/1e5 < exp(delta/T)){
        for(int i=0;i<m;i++) x[i]^=d[i]; u[k]^=1; cur+=delta;
        if(cur>best){ best=cur; memcpy(bu,u,nv); FILE*o=fopen(argv[4],"w"); for(int q=0;q<nv;q++) fprintf(o,"%d ",bu[q]); fclose(o); fprintf(stderr,"t=%.0f it=%ld T=%.2f best %d\n",el,it,T,best); }
      }
    }
  }
  fprintf(stderr,"done it=%ld best %d\n",it,best); printf("%d\n",best); return 0;
}
