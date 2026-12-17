#include <stdint.h>
#include <math.h>
int keep(int *order,int n,int *out,int w,int r,uint8_t *mask){
 int k=0;
 for(int i=0;i<n;i++){int p=order[i];if(mask[p])continue;
 out[k++]=p; int x=p%w,y=p/w;
 for(int b=-r;b<=r;b++)if(y+b>=0&&y+b<w)for(int a=-r;a<=r;a++)
 if(x+a>=0&&x+a<w&&a*a+b*b<=r*r)mask[p+b*w+a]=1;}
 return k;
}
void back(double *r,int s,int n,int st,double *out,int mode){
 int h=s/2;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++){
 double rms=0;if(mode==3){for(int l=0;l<s*s;l++)rms+=r[l]*r[l];rms=sqrt(rms/(s*s));}
 for(int y=0;y<s;y++)for(int x=0;x<s;x++){
 double a=*r++;out[(6-h+i*st+y)*640+6-h+j*st+x]+=mode==0?a:mode==1?fabs(a):mode==2?a*a:rms;}}
}
void med(float *a,float *b){
 for(int i=12;i<628;i++)for(int j=12;j<628;j++){
 float p[9];int n=0,k;
 for(int y=i-1;y<=i+1;y++)for(int x=j-1;x<=j+1;x++){
 float v=a[640*y+x];for(k=n;k>0&&p[k-1]>v;k--)p[k]=p[k-1];p[k]=v;n++;}
 *b++=p[4];}}
void hist(double *a,int n,int64_t *h){for(int i=0;i<n;i++){int t=(int)(a[i]*100000);h[t<200000?t:200000]++;}}
void box7(double *x,double *z){
 for(int y=3;y<637;y++)for(int j=3;j<637;j++){
 double u=0;for(int a=y-3;a<=y+3;a++)for(int b=j-3;b<=j+3;b++) u+=x[a*640+b];
 z[y*640+j]=u/49;}}
