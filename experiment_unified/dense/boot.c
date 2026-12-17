#include <stdint.h>
void resample(int *id,int *hit,int *end,int n,int *w,int *gt,int N,int B,double *r){
 for(int b=0;b<B;b++,w+=N){
 int fp=0,tp=0,g=0,m=0,best=0;
 for(int i=0;i<N;i++){g+=gt[i]*w[i];m+=w[i];}
 for(int l=0;l<n;l++){
 int a=w[id[l]];if(hit[l])tp+=a;else fp+=a;
 if(2*fp>m)break;
 if(end[l])best=tp;
 }
 r[b]=(double)best/g;
 }}
