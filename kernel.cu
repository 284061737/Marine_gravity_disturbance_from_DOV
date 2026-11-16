#include <functional>
#include <numeric>
#include <chrono>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include<iostream>
#include<fstream>
#include<string>
#include <vector>
#include <sstream>
#include <math.h>
#include <algorithm>
#include <cmath>
#include <stdio.h>
#include <stdlib.h>
using namespace std::chrono;
using namespace std;

#define Lon        141
#define Lat        141
#define N          Lon* Lat
#define PI         3.14159265358979323846
#define R          6381372
#define degtorad   0.017453292519943
#define dLambda    0.0167
#define dPhi       0.0167

// 保存公共中间计算量
struct KernelAlpha
{
    double K_Fun;
    double sinAlpha;
    double cosAlpha;
    double cosPhiq_rad;
};

// 【公共底层计算，只算一遍球面角距与K_Fun、方位角】
__device__ __host__ KernelAlpha ComputeBase(double Lambda_p, double Phi_p, double Lambda_q, double Phi_q)
{
    KernelAlpha res{};
    double dp = Phi_p * degtorad;
    double dq = Phi_q * degtorad;
    double dlam = (Lambda_p - Lambda_q) * degtorad;

    double cosPsi = sin(dp) * sin(dq) + cos(dp) * cos(dq) * cos(dlam);
    // 替换pow(x,2)提升GPU性能
    double sinPsi = sqrt(1.0 - cosPsi * cosPsi);

    double dlam_qp = (Lambda_q - Lambda_p) * degtorad;
    res.sinAlpha = sin(dlam_qp) * cos(dq) / sinPsi;
    res.cosAlpha = (cos(dp) * sin(dq) - sin(dp) * cos(dq) * cos(-dlam)) / sinPsi;

    double Psi = acos(cosPsi);
    double PsiHalf = Psi / 2.0;
    double cosPsi2 = cos(PsiHalf);
    double sinPsi2 = sin(PsiHalf);

    res.K_Fun = -cosPsi2 / (2 * sinPsi2 * sinPsi2)
        - cosPsi2 * (1.0 + 2.0 * sinPsi2) / (2.0 * sinPsi2 * (1.0 + sinPsi2))
        + 3.0 * sinPsi;
    res.cosPhiq_rad = cos(dq);
    return res;
}

//东西向 η
__device__ __host__ double Fun_DOV_WE(double Lambda_p, double Phi_p, double Lambda_q, double Phi_q)
{
    auto base = ComputeBase(Lambda_p, Phi_p, Lambda_q, Phi_q);
    const double C = -(9.8 / (4.0 * PI)) * degtorad * degtorad;
    return C * base.K_Fun * base.sinAlpha * base.cosPhiq_rad;
}

//南北向 ξ
__device__ __host__ double Fun_DOV_SN(double Lambda_p, double Phi_p, double Lambda_q, double Phi_q)
{
    auto base = ComputeBase(Lambda_p, Phi_p, Lambda_q, Phi_q);
    const double C = -(9.8 / (4.0 * PI)) * degtorad * degtorad;
    return C * base.K_Fun * base.cosAlpha * base.cosPhiq_rad;
}

__global__ void addArrays(double* Lambda, double* Phi, double* ker_MatNN_Lon, double* ker_MatNN_Lat)
{
    double Lambda_p, Phi_p;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const double waveletcf[6][2] = {
                         {0.083333333,	0.1875},
                         {0.25,	0.125         },
                         {0.416666667,	0.1875},
                         {0.583333333,	0.1875},
                         {0.75,	0.125         },
                         {0.916666667,	0.1875} };
    if (tid < N)
    {
        Lambda_p = Lambda[tid];
        Phi_p = Phi[tid];
        double Lambda_q1, Lambda_q2, Phi_q1, Phi_q2;
        for (int b = 0; b < N; b++)
        {
            Lambda_q2 = Lambda[b] + dLambda / 2.0;
            Lambda_q1 = Lambda[b] - dLambda / 2.0;
            Phi_q2 = Phi[b] + dPhi / 2.0;
            Phi_q1 = Phi[b] - dPhi / 2.0;
            double sumlon = 0, sumlat = 0;
            if (b != tid)
            {
                for (int i = 0; i < 6; i++)
                {
                    for (int j = 0; j < 6; j++)
                    {
                        double Lambda_q = (Lambda_q2 + Lambda_q1) / 2.0 + 1e-6;
                        double Phi_q = (Phi_q2 + Phi_q1) / 2.0 + 1e-6;
                        double wavecoef = waveletcf[i][1] * waveletcf[j][1];
                        double dxdy = (Lambda_q2 - Lambda_q1) * (Phi_q2 - Phi_q1);
                        sumlon += wavecoef * Fun_DOV_WE(Lambda_p, Phi_p, Lambda_q, Phi_q) * dxdy;
                        sumlat += wavecoef * Fun_DOV_SN(Lambda_p, Phi_p, Lambda_q, Phi_q) * dxdy;
                    }
                }
            }
            ker_MatNN_Lon[tid * N + b] = sumlon;
            ker_MatNN_Lat[tid * N + b] = sumlat;
        }
    }
}

int main()
{
    auto start_time = high_resolution_clock::now();
    double* Lambda = new double[N];
    double* Phi = new double[N];
    double* ker_MatNN_Lon = new double[N * N];
    double* ker_MatNN_Lat = new double[N * N];
    double* dev_Lambda, * dev_Phi, * dev_ker_MatNN_Lon, * dev_ker_MatNN_Lat;

    auto loadXY = [](const string& filename, double* Lambda, double* Phi, int expectedN) -> bool {
        ifstream infile(filename);
        if (!infile) return false;
        string line;
        int idx = 0;
        getline(infile, line);
        if (line.find("lon") == string::npos && line.find("x") == string::npos)
            infile.seekg(0);
        while (getline(infile, line) && idx < expectedN) {
            istringstream iss(line);
            double lonval, phival;
            if (iss >> lonval >> phival) {
                Lambda[idx] = lonval;
                Phi[idx] = phival;
                ++idx;
            }
        }
        return idx == expectedN;
    };

    if (!loadXY("lon_lat_2d_grid.txt", Lambda, Phi, N)) {
        cerr << "读取 lon_lat_2d_grid.txt 失败或数据不完整。" << endl;
        delete[] Lambda; delete[] Phi;
        return 1;
    }

    cudaMalloc((void**)&dev_Lambda, N * sizeof(double));
    cudaMalloc((void**)&dev_Phi, N * sizeof(double));
    cudaMalloc((void**)&dev_ker_MatNN_Lon, N * N * sizeof(double));
    cudaMalloc((void**)&dev_ker_MatNN_Lat, N * N * sizeof(double));
    cudaMemcpy(dev_Lambda, Lambda, N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_Phi, Phi, N * sizeof(double), cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    addArrays << <blocksPerGrid, threadsPerBlock >> > (dev_Lambda, dev_Phi, dev_ker_MatNN_Lon, dev_ker_MatNN_Lat);

    cudaMemcpy(ker_MatNN_Lon, dev_ker_MatNN_Lon, N * N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(ker_MatNN_Lat, dev_ker_MatNN_Lat, N * N * sizeof(double), cudaMemcpyDeviceToHost);

    ofstream file_lat("Lat141.bin", ios::binary);
    file_lat.write(reinterpret_cast<char*>(ker_MatNN_Lat), N * N * sizeof(double));
    file_lat.close();
    ofstream file_lon("Lon141.bin", ios::binary);
    file_lon.write(reinterpret_cast<char*>(ker_MatNN_Lon), N * N * sizeof(double));
    file_lon.close();

    cudaFree(dev_Lambda);
    cudaFree(dev_Phi);
    cudaFree(dev_ker_MatNN_Lon);
    cudaFree(dev_ker_MatNN_Lat);
    delete[] Lambda;
    delete[] Phi;
    delete[] ker_MatNN_Lon;
    delete[] ker_MatNN_Lat;

    auto end_time1 = high_resolution_clock::now();
    auto duration1 = duration_cast<microseconds>(end_time1 - start_time);
    int sec1 = duration1.count() / 1000000;
    cout << "计算花费了 " << sec1 << " 秒" << endl;
    return 0;
}
