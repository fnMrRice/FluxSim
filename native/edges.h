// The CPU solver handles its own full sweep. On CUDA each colour is a launch.
KERNEL project_color(int n, int first, V* x, const int* pairs, const float* mobility,
                     const float* rest, const float* coeff, float* lam) {
    LOOP(k,n) {
        const int e=k+first;
        if(coeff[e*2]==0.f) continue;
        const int a=pairs[e*2],b=pairs[e*2+1];
        const V d=x[a]-x[b];
        const float len=norm(d);
        if(len<1.e-8f) continue;
        const float dl=-(len-rest[e]+coeff[e*2+1]*lam[e])*coeff[e*2];
        lam[e]+=dl;
        const V delta=d*(dl/len);
        x[a]=x[a]+delta*mobility[a];
        x[b]=x[b]-delta*mobility[b];
    }
}
