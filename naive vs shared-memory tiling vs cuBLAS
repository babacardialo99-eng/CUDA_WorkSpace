%%writefile matmul.cu
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define TILE_WIDTH 32

// ========== NAIVE KERNEL (given): 1 thread = 1 output, all reads from global memory ============
__global__ void naive_matmul(const float *a, const float *b, float *c, int n) {
    
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;

float sum = 0.0f;
for (int k = 0; k < n; k++)  {
     if (row < n && col < n) {
     sum += a[row * n + k] * b[k * n + col];
    }
 }
if (row < n && col < n) {
  c[row * n + col] = sum;    
 }
} // closed kernel 

// ========== TILED KERNEL ( My TURN): the algorithm from the video ============== //
// C = A x B, all n x n, row-major.
// Steps: declare 2 shared tiles -> row/col -> loop over tiles:
//        load a_tile + b_tile (0 if out of bounds) -> __syncthreads() ->
//        multiply-add over the tile -> __syncthreads() -> after the loop, store C.

__global__ void tiled_matmul(const float *a, const float *b, float *c, int n) {

    __shared__ float a_tile[TILE_WIDTH * TILE_WIDTH]; // read along col axis
    __shared__ float b_tile[TILE_WIDTH * TILE_WIDTH]; // read along row axix
        
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    int tx = threadIdx.x; // position inside the tile column. 
    int ty = threadIdx.y; // position inside the tile row.
    
    float sum_threads = 0.0f;

    for (int tile_offset = 0; tile_offset  <  n; tile_offset += TILE_WIDTH) {
    
    // 1a.===============  load ONE value of A into a_tile =============== 
    // a_col: tells this thread which column of A to load: 
       int a_col = tile_offset + tx;

    // 1a. load ONE value of A into a_tile:

    if (a_col < n && row < n)  {
    a_tile[ty * TILE_WIDTH + tx] =     // shared memory(destination)
    a[row  *  n  +  a_col];            // global memory
    } else {
    a_tile[ty * TILE_WIDTH + tx] = 0.0f; // zero padding   
    }


// 1b:========= load ONE value of B into b_tile =========

    int b_row = tile_offset  + ty;
    if (b_row < n  &&  col < n)  {
        b_tile[ty * TILE_WIDTH  +  tx]  =  
        b[b_row  *  n  +  col];   
    }  else {
       b_tile[ty * TILE_WIDTH  +  tx]  =  0.0f;    
    }

// ======== wait for both tiles to be loaded =============
__syncthreads();


// ======== Multiply the 2 tiles ======== 
for (int i = 0; i < TILE_WIDTH; i++)  {
 sum_threads +=  a_tile[ty * TILE_WIDTH + i] *  b_tile[i * TILE_WIDTH + tx];
   }
__syncthreads();  // Wait before the next piece overwrites the tiles.
}  

    // 5: store the final result:
    if (row < n  &&  col < n) {
       c[row  *  n  +  col]  =  sum_threads;
     }
 }
