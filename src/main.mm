#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <algorithm>

static float l2err(const std::vector<float>& a, const std::vector<float>& b){
  double s=0; for(size_t i=0;i<a.size();++i){ double d=a[i]-b[i]; s+=d*d; }
  return std::sqrt(s / a.size());
}
static void step_cpu(const std::vector<float>& u0, std::vector<float>& u1,
                     int nx, int ny, float alpha, float dt, float dx){
  auto id=[&](int x,int y){return y*nx + x;};
  for(int j=0;j<ny;++j) for(int i=0;i<nx;++i){
    int il=std::max(i-1,0), ir=std::min(i+1,nx-1);
    int ju=std::max(j-1,0), jd=std::min(j+1,ny-1);
    float c=u0[id(i,j)];
    float lap=(u0[id(i,ju)]+u0[id(i,jd)]+u0[id(il,j)]+u0[id(ir,j)]-4.f*c)/(dx*dx);
    u1[id(i,j)] = c + alpha*dt*lap;
  }
}

int main(){
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if(!device){ fprintf(stderr,"No Metal device.\n"); return 1; }
    id<MTLCommandQueue> queue = [device newCommandQueue];

    // metallib copied next to the built binary by CMake POST_BUILD step
    NSString* exePath = [[NSBundle mainBundle] executablePath];
    NSString* binDir  = exePath ? [exePath stringByDeletingLastPathComponent] : [[NSFileManager defaultManager] currentDirectoryPath];
    NSString* libPath = [binDir stringByAppendingPathComponent:@"heat2d.metallib"];

    NSError* err=nil;
    NSURL* libURL = [NSURL fileURLWithPath:libPath];
    id<MTLLibrary> lib = [device newLibraryWithURL:libURL error:&err];
    if(!lib){ fprintf(stderr,"Failed to load metallib: %s\n", [[err localizedDescription] UTF8String]); return 1; }
    id<MTLFunction> fun = [lib newFunctionWithName:@"heat2d_tiled"];
    id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fun error:&err];
    if(!pipe){ fprintf(stderr,"Pipeline error: %s\n", [[err localizedDescription] UTF8String]); return 1; }

    const int nx=2048, ny=2048, steps=200;
    const float dx=1.f/nx, alpha=1.0f, dt=0.20f*dx*dx;
    const size_t N=(size_t)nx*ny;

    std::vector<float> h0(N,0.f), h1(N,0.f), href0, href1(N,0.f);
    for(int j=0;j<ny;++j) for(int i=0;i<nx;++i){
      float x=(i-0.5f*nx)/(0.1f*nx), y=(j-0.5f*ny)/(0.1f*ny);
      h0[(size_t)j*nx+i] = std::exp(-(x*x+y*y));
    }
    href0 = h0;

    auto t0=std::chrono::high_resolution_clock::now();
    for(int s=0;s<steps;++s){ step_cpu(href0, href1, nx, ny, alpha, dt, dx); std::swap(href0, href1); }
    auto t1=std::chrono::high_resolution_clock::now();
    double ms_cpu=std::chrono::duration<double,std::milli>(t1-t0).count();

    id<MTLBuffer> b0 = [device newBufferWithLength:N*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b1 = [device newBufferWithLength:N*sizeof(float) options:MTLResourceStorageModeShared];
    memcpy([b0 contents], h0.data(), N*sizeof(float));

    // Reasonable threadgroup; adapt to device
    NSUInteger w = pipe.threadExecutionWidth;
    MTLSize tg = MTLSizeMake(w, 8, 1);
    MTLSize grid = MTLSizeMake(((nx + tg.width -1)/tg.width)*tg.width,
                               ((ny + tg.height-1)/tg.height)*tg.height, 1);

    auto g0=std::chrono::high_resolution_clock::now();
    for(int s=0;s<steps;++s){
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      [enc setBuffer:b0 offset:0 atIndex:0];
      [enc setBuffer:b1 offset:0 atIndex:1];

      // store scalars in locals; pass their addresses
      int nx_loc = nx, ny_loc = ny;
      float alpha_loc = alpha, dt_loc = dt, dx_loc = dx;
      [enc setBytes:&nx_loc     length:sizeof(nx_loc)     atIndex:2];
      [enc setBytes:&ny_loc     length:sizeof(ny_loc)     atIndex:3];
      [enc setBytes:&alpha_loc  length:sizeof(alpha_loc)  atIndex:4];
      [enc setBytes:&dt_loc     length:sizeof(dt_loc)     atIndex:5];
      [enc setBytes:&dx_loc     length:sizeof(dx_loc)     atIndex:6];

      [enc dispatchThreads:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      std::swap(b0, b1);
    }
    auto g1=std::chrono::high_resolution_clock::now();
    double ms_gpu=std::chrono::duration<double,std::milli>(g1-g0).count();

    std::vector<float> hgpu(N);
    memcpy(hgpu.data(), [b0 contents], N*sizeof(float));
    float errL2 = l2err(href0, hgpu);
    printf("CPU: %.1f ms, GPU(Metal): %.1f ms, speedup: %.2fx, L2 error: %.3e\n",
           ms_cpu, ms_gpu, ms_cpu/(ms_gpu+1e-9), errL2);
  }
  return 0;
}
