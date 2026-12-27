#pragma once
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#define KERNEL extern "C" __global__ void
#define LOOP(i,n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=gridDim.x*blockDim.x)
#else
#include <cmath>
#define FN inline
#define KERNEL extern "C" __declspec(dllexport) void
#define LOOP(i,n) for(int i=0;i<(n);++i)
#endif

struct V {float x,y,z;};
FN V operator+(V a,V b){ return {a.x+b.x,a.y+b.y,a.z+b.z}; }
FN V operator-(V a,V b){ return {a.x-b.x,a.y-b.y,a.z-b.z}; }
FN V operator-(V a){ return {-a.x,-a.y,-a.z}; }
FN V operator*(V a,float w){ return {a.x*w,a.y*w,a.z*w}; }
FN V operator*(float w,V a){ return a*w; }
FN V operator/(V a,float w){ return {a.x/w,a.y/w,a.z/w}; }
FN float dot(V a,V b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
FN V cross(V a,V b){ return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
FN float norm(V a){ return sqrtf(dot(a,a)); }
#ifdef __CUDACC__
FN void add(V* p,V v){ atomicAdd(&p->x,v.x); atomicAdd(&p->y,v.y); atomicAdd(&p->z,v.z); }
FN void add_int(int* p,int v){ atomicAdd(p,v); }
FN int exchange(int* p,int v){ return atomicExch(p,v); }
#else
FN void add(V* p,V v){ *p=*p+v; }
FN void add_int(int* p,int v){ *p+=v; }
FN int exchange(int* p,int v){ int old=*p; *p=v; return old; }
#endif
