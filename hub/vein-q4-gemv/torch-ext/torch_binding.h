#pragma once

#include <torch/torch.h>

void gemv_q4_0(torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& weight);
void gemv_q4_0_repacked(torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& weight);
