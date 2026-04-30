#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>



// 3a kernel
__global__ void histGlobalKernel(int *d_A, int *d_B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Divide by 100 to easily categorize [0-99] into bin 0, [100-199] into bin 1, etc.
        int bin = d_A[i] / 100;
        atomicAdd(&d_B[bin], 1);
    }
}

// 3b kernel
__global__ void histSharedKernel(int *d_A, int *d_B, int n) {
    // local historgram
    __shared__ int temp_B[10];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // initializing shared mem = 0
    if (tid < 10) {
        temp_B[tid] = 0;
    }
    __syncthreads(); // barrier
    
    if (i < n) {
        int bin = d_A[i] / 100;
        atomicAdd(&temp_B[bin], 1); // local histogram in shared mem
    }
    __syncthreads();
    
    if (tid < 10) { // adding local bin totals -> global arr
        atomicAdd(&d_B[tid], temp_B[tid]);
    }
}

// 3c kernel
__global__ void prefixSumKernel(int *d_B, int *d_C) {
    __shared__ int temp[10];
    int tid = threadIdx.x;
    
    if (tid < 10) {
        temp[tid] = d_B[tid];
    }
    __syncthreads();
    
    // hillis steele algo
    for (int offset = 1; offset < 10; offset *= 2) {
        int val = 0;
        if (tid >= offset) {
            val = temp[tid - offset];
        }
        __syncthreads();
        if (tid >= offset) {
            temp[tid] += val;
        }
        __syncthreads();
    }
    
    // writeback to global mem
    if (tid < 10) {
        d_C[tid] = temp[tid];
    }
}


int countElements(const char* filename) {
    FILE *fp = fopen(filename, "r");
    if (!fp) return 0;
    
    int count = 0;
    int temp;
    while (fscanf(fp, "%d,", &temp) == 1) {
        count++;
    }
    fclose(fp);
    return count;
}

// --- MAIN CODE ---
int main() {
    // Implement your solution for question 3. The input file is inp.txt
    // and contains an array A (range of values is 0-999).
    // Running this program should output three files:
    //  (1) q3a.txt which contains an array B of size 10 that keeps a count of
    //      the entries in each of the ranges: [0, 99], [100, 199], [200, 299], ..., [900, 999].
    //      For this part, the array B should reside in global GPU memory during computation.
    //  (2) q3b.txt which contains the same array B as in the previous part. However,
    //      you must use shared memory to represent a local copy of B in each block, and
    //      combine all local copies at the end to get a global copy of B.
    //  (3) q3c.txt which contains an array C of size 10 that keeps a count of
    //      the entries in each of the ranges: [0, 99], [0, 199], [0, 299], ..., [0, 999].
    //      You should only use array B for this part (do not use the original input array A).
    const char* inputFile = "inp.txt";
    int n = countElements(inputFile);
    
    if (n == 0) {
        return 1;
    }

    size_t size_A = n * sizeof(int);
    size_t size_10 = 10 * sizeof(int);
    // host
    int *h_A = (int*)malloc(size_A);
    int h_B_global[10] = {0};
    int h_B_shared[10] = {0};
    int h_C[10] = {0};

    FILE *fp = fopen(inputFile, "r");
    for (int i = 0; i < n; i++) {
        fscanf(fp, "%d,", &h_A[i]);
    }
    fclose(fp);

    // device
    int *d_A, *d_B_global, *d_B_shared, *d_C;
    cudaMalloc((void**)&d_A, size_A);
    cudaMalloc((void**)&d_B_global, size_10);
    cudaMalloc((void**)&d_B_shared, size_10);
    cudaMalloc((void**)&d_C, size_10);

    // copy memory to device
    cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_global, h_B_global, size_10, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_shared, h_B_shared, size_10, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    // 3a and 3b
    histGlobalKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B_global, n);
    histSharedKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B_shared, n);
    
    cudaDeviceSynchronize();

    //3c
    prefixSumKernel<<<1, 10>>>(d_B_shared, d_C);
    
    cudaDeviceSynchronize();

    //copy mem to host
    cudaMemcpy(h_B_global, d_B_global, size_10, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_B_shared, d_B_shared, size_10, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C, d_C, size_10, cudaMemcpyDeviceToHost);

    FILE *out3a = fopen("q3a.txt", "w");
    FILE *out3b = fopen("q3b.txt", "w");
    FILE *out3c = fopen("q3c.txt", "w");

    for (int i = 0; i < 10; i++) {
        fprintf(out3a, "%d", h_B_global[i]);
        fprintf(out3b, "%d", h_B_shared[i]);
        fprintf(out3c, "%d", h_C[i]);
        
        if (i < 9) {
            fprintf(out3a, ", ");
            fprintf(out3b, ", ");
            fprintf(out3c, ", ");
        }
    }

    fclose(out3a);
    fclose(out3b);
    fclose(out3c);



    cudaFree(d_A);
    cudaFree(d_B_global);
    cudaFree(d_B_shared);
    
    cudaFree(d_C);
    free(h_A);

    return 0;
}