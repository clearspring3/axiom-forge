// Simulated annealing for QArena ebit placement: minimize sum over module pairs and graphs of max bipartite matching.
// usage: ebit_sa inst.txt init.json(or -) out.json seconds seed [T0] [T1]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
int n,K,V,G,E,m;
int *eu,*ev,*evu,*evv,*eg;
int **inc,*ninc;   // edges incident to qubit
int *mod_;
int S[64][64];     // score per module pair (a<b)
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint64_t rs=88172645463325252ull; static inline uint64_t rnd(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return rs;}
// matching workspace
int *lid,*rid,*lstamp,*rstamp,stamp=0; int *adjh,*adjn,*adjt; int nl,nr,na; int *ml,*mr,*vis,visst=0;
int *lv,*rv;
static int aug(int u){ for(int k=adjh[u];k>=0;k=adjn[k]){int w=adjt[k]; if(vis[w]==visst) continue; vis[w]=visst; if(mr[w]<0||aug(mr[w])){ml[u]=w;mr[w]=u;return 1;}} return 0; }
static int pair_score(int a,int b){ // a<b
  int tot=0;
  for(int g=0;g<G;g++){
    stamp++; nl=nr=na=0;
    for(int q=0;q<n;q++){ if(mod_[q]!=a) continue;
      for(int k=0;k<ninc[q];k++){ int e=inc[q][k]; if(eg[e]!=g) continue; int o,vo,vq; if(eu[e]==q){o=ev[e];vq=evu[e];vo=evv[e];} else {o=eu[e];vq=evv[e];vo=evu[e];}
        if(mod_[o]!=b) continue;
        if(lstamp[vq]!=stamp){lstamp[vq]=stamp;lid[vq]=nl++; adjh[lid[vq]]=-1;}
        if(rstamp[vo]!=stamp){rstamp[vo]=stamp;rid[vo]=nr++;}
        int L=lid[vq],R=rid[vo]; adjt[na]=R; adjn[na]=adjh[L]; adjh[L]=na; na++; } }
    if(!na) continue;
    for(int i=0;i<nl;i++) ml[i]=-1; for(int i=0;i<nr;i++) mr[i]=-1;
    // greedy
    for(int u=0;u<nl;u++) for(int k=adjh[u];k>=0;k=adjn[k]) if(mr[adjt[k]]<0){ml[u]=adjt[k];mr[adjt[k]]=u;break;}
    int c=0; for(int u=0;u<nl;u++) if(ml[u]>=0) c++;
    for(int u=0;u<nl;u++) if(ml[u]<0){ visst++; if(aug(u)) c++; }
    tot+=c;
  }
  return tot;
}
static int total(){ int t=0; for(int a=0;a<m;a++) for(int b=a+1;b<m;b++){ S[a][b]=pair_score(a,b); t+=S[a][b]; } return t; }
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); if(fscanf(f,"%d %d %d %d %d",&n,&K,&V,&G,&E)!=5) return 1; m=n/K;
  eu=malloc(E*4);ev=malloc(E*4);evu=malloc(E*4);evv=malloc(E*4);eg=malloc(E*4);
  ninc=calloc(n,4); for(int i=0;i<E;i++){ if(fscanf(f,"%d %d %d %d %d",&eu[i],&ev[i],&evu[i],&evv[i],&eg[i])!=5) return 1; ninc[eu[i]]++; ninc[ev[i]]++; }
  fclose(f); inc=malloc(n*sizeof(int*)); int*fill=calloc(n,4); for(int q=0;q<n;q++) inc[q]=malloc(ninc[q]*4);
  for(int i=0;i<E;i++){ inc[eu[i]][fill[eu[i]]++]=i; inc[ev[i]][fill[ev[i]]++]=i; }
  lid=malloc(V*4);rid=malloc(V*4);lstamp=calloc(V,4);rstamp=calloc(V,4);adjh=malloc(V*4);adjn=malloc(2*E*4);adjt=malloc(2*E*4);ml=malloc(V*4);mr=malloc(V*4);vis=calloc(V,4);
  mod_=malloc(n*4);
  if(!strcmp(argv[2],"rand")){ rs^=(uint64_t)atoll(argv[5])*0x9E3779B97F4A7C15ull; for(int q=0;q<n;q++) mod_[q]=q/K; for(int q=n-1;q>0;q--){int j=rnd()%(q+1);int t=mod_[q];mod_[q]=mod_[j];mod_[j]=t;} }
  else if(strcmp(argv[2],"-")){ FILE*g=fopen(argv[2],"r"); char buf[1<<16]; size_t len=fread(buf,1,sizeof(buf)-1,g); buf[len]=0; fclose(g); char*p=strchr(buf,'['); for(int q=0;q<n;q++){ p++; mod_[q]=strtol(p,&p,10); } }
  else for(int q=0;q<n;q++) mod_[q]=q/K;
  double secs=atof(argv[4]); rs^=(uint64_t)atoll(argv[5])*0x9E3779B97F4A7C15ull; for(int i=0;i<10;i++) rnd();
  double T0=argc>6?atof(argv[6]):1.0, T1=argc>7?atof(argv[7]):0.05;
  int cur=total(), best=cur; int *bestm=malloc(n*4); memcpy(bestm,mod_,n*4);
  fprintf(stderr,"init %d\n",cur);
  double t0=now(), tl; long it=0; int newS[2][64];
  while((tl=now()-t0)<secs){
    double T=T0*pow(T1/T0,tl/secs);
    for(int rep=0;rep<64;rep++){
      it++;
      int q1=rnd()%n, q2=rnd()%n; int A=mod_[q1],B=mod_[q2]; if(A==B) continue;
      mod_[q1]=B; mod_[q2]=A;
      int delta=0;
      for(int x=0;x<m;x++){ if(x!=A){ int a=A<x?A:x,b=A<x?x:A; newS[0][x]=pair_score(a,b); delta+=newS[0][x]-S[a][b]; }
                            if(x!=B && x!=A){ int a=B<x?B:x,b=B<x?x:B; newS[1][x]=pair_score(a,b); delta+=newS[1][x]-S[a][b]; } }
      if(delta<=0 || (double)(rnd()%1000000)/1e6 < exp(-delta/T)){
        for(int x=0;x<m;x++){ if(x!=A){int a=A<x?A:x,b=A<x?x:A; S[a][b]=newS[0][x];} if(x!=B&&x!=A){int a=B<x?B:x,b=B<x?x:B; S[a][b]=newS[1][x];} }
        cur+=delta;
        if(cur<best){ best=cur; memcpy(bestm,mod_,n*4); FILE*o=fopen(argv[3],"w"); fprintf(o,"{\"module\": ["); for(int q=0;q<n;q++) fprintf(o,"%s%d",q?", ":"",bestm[q]); fprintf(o,"]}\n"); fclose(o); fprintf(stderr,"t=%.0f it=%ld T=%.3f best %d\n",tl,it,T,best); }
      } else { mod_[q1]=A; mod_[q2]=B; }
    }
  }
  fprintf(stderr,"done it=%ld best %d cur %d\n",it,best,cur);
  printf("%d\n",best);
  return 0;
}
