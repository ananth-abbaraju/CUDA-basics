#include <stdio.h>
#include <stdlib.h>

#include <cuda.h>


// part a - min
__global__ void minKernel(int *d_A, int *d_min, int n) {
    // global thread id
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) { 
        atomicMin(d_min, d_A[i]);
    }
}

// part b - last dig of each
__global__ void lastDigitKernel(int *d_A, int *d_B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d_B[i] = d_A[i] % 10; // ones place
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

int main() {
    // Implement your solution for question 2. The input file is inp.txt
    // and contains an array A.
    // Running this program should output two files:
    //  (1) q2a.txt which contains the minimum value in the input array
    //  (2) q2b.txt which contains an array B (in the same format as inp.txt)
    //      where B[i] = the last digit of A[i]

    const char* inputFile = "inp.txt";

    int n = countElements(inputFile);
    if (n == 0) {
        return 1;
    }

    size_t size = n * sizeof(int);

    // allocate host/cpu mem
    int *h_A = (int*)malloc(size);
    int *h_B = (int*)malloc(size);
    int h_min = 999; // max

    
    FILE *fp = fopen(inputFile, "r");

    for (int i = 0; i < n; i++) {// read data 
        fscanf(fp, "%d,", &h_A[i]);
    }

    fclose(fp);

    // allocate device/gpu mem
    int *d_A, *d_B, *d_min;

    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_min, sizeof(int));

    // transfer data - host to device
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_min, &h_min, sizeof(int), cudaMemcpyHostToDevice);

    // calculate grid/block dims
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    // launch kernels
    minKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_min, n);
    lastDigitKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, n);

    cudaDeviceSynchronize(); // synchroinize gpu threads

    // transfer dat back to host
    cudaMemcpy(&h_min, d_min, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_B, d_B, size, cudaMemcpyDeviceToHost);

    FILE *outA = fopen("q2a.txt", "w");
    fprintf(outA, "%d", h_min);
    fclose(outA);

    FILE *outB = fopen("q2b.txt", "w");
    for (int i = 0; i < n; i++) {
        fprintf(outB, "%d", h_B[i]);
        if (i < n - 1) fprintf(outB, ", "); // Added the space after the comma
    }
    fclose(outB);

    // memory clean up
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_min);

    free(h_A);
    free(h_B);
    
    return 0;
}