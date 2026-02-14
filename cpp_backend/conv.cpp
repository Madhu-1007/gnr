#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>

namespace py = pybind11;

using Tensor4D = std::vector<std::vector<std::vector<std::vector<double>>>>;
using Tensor5D = std::vector<std::vector<std::vector<std::vector<std::vector<double>>>>>;

// =======================================
// FORWARD (Batch)
// input:  (B, C_in, H, W)
// kernel: (C_out, C_in, K, K)
// output: (B, C_out, H_out, W_out)
// =======================================

Tensor4D conv_forward_batch(
    const Tensor4D& input,
    const Tensor4D& kernel,
    const std::vector<double>& bias
) {
    int B = input.size();
    int C_in = input[0].size();
    int H = input[0][0].size();
    int W = input[0][0][0].size();

    int C_out = kernel.size();
    int K = kernel[0][0].size();

    int out_h = H - K + 1;
    int out_w = W - K + 1;

    Tensor4D output(
        B,
        std::vector<std::vector<std::vector<double>>>(
            C_out,
            std::vector<std::vector<double>>(
                out_h,
                std::vector<double>(out_w, 0.0)
            )
        )
    );

    for (int b = 0; b < B; b++) {
        for (int oc = 0; oc < C_out; oc++) {
            for (int i = 0; i < out_h; i++) {
                for (int j = 0; j < out_w; j++) {

                    double sum = 0.0;

                    for (int ic = 0; ic < C_in; ic++) {
                        for (int ki = 0; ki < K; ki++) {
                            for (int kj = 0; kj < K; kj++) {
                                sum += input[b][ic][i+ki][j+kj] *
                                       kernel[oc][ic][ki][kj];
                            }
                        }
                    }

                    sum += bias[oc];
                    output[b][oc][i][j] = sum;
                }
            }
        }
    }

    return output;
}


// =======================================
// BACKWARD (Batch)
// =======================================

py::tuple conv_backward_batch(
    const Tensor4D& input,
    const Tensor4D& kernel,
    const Tensor4D& grad_output
) {

    int B = input.size();
    int C_in = input[0].size();
    int H = input[0][0].size();
    int W = input[0][0][0].size();

    int C_out = kernel.size();
    int K = kernel[0][0].size();

    int out_h = H - K + 1;
    int out_w = W - K + 1;

    Tensor4D grad_input(
        B,
        std::vector<std::vector<std::vector<double>>>(
            C_in,
            std::vector<std::vector<double>>(
                H,
                std::vector<double>(W, 0.0)
            )
        )
    );

    Tensor4D grad_kernel(
        C_out,
        std::vector<std::vector<std::vector<double>>>(
            C_in,
            std::vector<std::vector<double>>(
                K,
                std::vector<double>(K, 0.0)
            )
        )
    );

    std::vector<double> grad_bias(C_out, 0.0);

    for (int b = 0; b < B; b++) {
        for (int oc = 0; oc < C_out; oc++) {
            for (int i = 0; i < out_h; i++) {
                for (int j = 0; j < out_w; j++) {

                    double go = grad_output[b][oc][i][j];
                    grad_bias[oc] += go;

                    for (int ic = 0; ic < C_in; ic++) {
                        for (int ki = 0; ki < K; ki++) {
                            for (int kj = 0; kj < K; kj++) {

                                grad_input[b][ic][i+ki][j+kj] +=
                                    kernel[oc][ic][ki][kj] * go;

                                grad_kernel[oc][ic][ki][kj] +=
                                    input[b][ic][i+ki][j+kj] * go;
                            }
                        }
                    }
                }
            }
        }
    }

    return py::make_tuple(grad_input, grad_kernel, grad_bias);
}

PYBIND11_MODULE(cpp_conv, m) {
    m.def("conv_forward_batch", &conv_forward_batch);
    m.def("conv_backward_batch", &conv_backward_batch);
}
