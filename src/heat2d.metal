#include <metal_stdlib>
using namespace metal;
kernel void heat2d_tiled(
  device const float* u0 [[ buffer(0) ]],
  device float*       u1 [[ buffer(1) ]],
  constant int&       nx [[ buffer(2) ]],
  constant int&       ny [[ buffer(3) ]],
  constant float&     alpha [[ buffer(4) ]],
  constant float&     dt [[ buffer(5) ]],
  constant float&     dx [[ buffer(6) ]],
  uint2 tid [[thread_position_in_grid]]
){
  int i = tid.x, j = tid.y;
  if (i >= nx || j >= ny) return;
  auto id = [&](int x,int y)->int { return y*nx + x; };
  int il = max(i-1, 0), ir = min(i+1, nx-1);
  int ju = max(j-1, 0), jd = min(j+1, ny-1);
  float c = u0[id(i,j)];
  float lap = (u0[id(i,ju)] + u0[id(i,jd)] + u0[id(il,j)] + u0[id(ir,j)] - 4.0f*c) / (dx*dx);
  u1[id(i,j)] = c + alpha * dt * lap;
}
