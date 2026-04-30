#include <stdio.h>
#include <stdlib.h>

#include <cuda.h>
#include <thrust/scan.h>
#include <thrust/device_ptr.h>



__global__ void predicateKernel(int *d_A, int *d_is_odd, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d_is_odd[i] = (d_A[i] % 2 != 0) ? 1 : 0;
    }
}

__global__ void scatterKernel(int *d_A, int *d_is_odd, int *d_scan, int *d_D, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (d_is_odd[i] == 1) { // if marked as odd, move

            int target_idx = d_scan[i]; // scan holds exact index for new arr
            d_D[target_idx] = d_A[i];
        }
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
    // Implement your solution for question 4. The input file is inp.txt
    // and contains an array A.
    // Running this program should output one file:
    //  (1) q4.txt which contains an array D such that D contains only the odd
    //      numbers from the input array. You should preserve the order of the
    //      numbers as they are in the input array.
    const char* inputFile = "inp.txt";
    int n = countElements(inputFile);
    
    if (n == 0) {
        return 1;
    }

    size_t size = n * sizeof(int);

    // host
    int *h_A = (int*)malloc(size);
    
    FILE *fp = fopen(inputFile, "r");
    for (int i = 0; i < n; i++) {
        fscanf(fp, "%d,", &h_A[i]);
    }
    fclose(fp);

    // device
    int *d_A, *d_is_odd, *d_scan, *d_D;
    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_is_odd, size);
    cudaMalloc((void**)&d_scan, size);
    cudaMalloc((void**)&d_D, size); 

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);// copy input to device

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    // pred
    predicateKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_is_odd, n);
    cudaDeviceSynchronize();

    // exclusive scan/prefix
    thrust::device_ptr<int> dev_ptr_is_odd(d_is_odd);
    thrust::device_ptr<int> dev_ptr_scan(d_scan);
    thrust::exclusive_scan(dev_ptr_is_odd, dev_ptr_is_odd + n, dev_ptr_scan);
    
    cudaDeviceSynchronize();

    scatterKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_is_odd, d_scan, d_D, n);
    cudaDeviceSynchronize();



    // num odd: value of last pred + value of last scan

    int last_is_odd, last_scan;
    cudaMemcpy(&last_is_odd, &d_is_odd[n - 1], sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last_scan, &d_scan[n - 1], sizeof(int), cudaMemcpyDeviceToHost);
    
    int total_odds = last_is_odd + last_scan;

    size_t out_size = total_odds * sizeof(int);
    int *h_D = (int*)malloc(out_size);
    cudaMemcpy(h_D, d_D, out_size, cudaMemcpyDeviceToHost);

    FILE *out = fopen("q4.txt", "w");
    for (int i = 0; i < total_odds; i++) {
        fprintf(out, "%d", h_D[i]);
        if (i < total_odds - 1) fprintf(out, ", ");
    }
    fclose(out);


    cudaFree(d_A);
    cudaFree(d_is_odd);
    cudaFree(d_scan);
    cudaFree(d_D);

    free(h_A);
    free(h_D);

    return 0;
}