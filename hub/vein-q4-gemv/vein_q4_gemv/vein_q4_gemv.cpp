#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

// metal-cpp headers (provided by the kernel-builder metal-cpp dependency).
#include <Metal/Metal.hpp>
#include <Foundation/NSSharedPtr.hpp>

#include <dispatch/dispatch.h>
#include <torch/mps.h>
#include <torch/torch.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "torch_binding.h"

// C interface from metallib_loader.mm (macOS only; this file is Metal-only).
extern "C" void* loadEmbeddedMetalLibrary(void* device, const char** errorMsg);
extern "C" void* getMPSDevice();

namespace {

struct GemvParams {
  uint32_t M;
  uint32_t K;
  uint32_t row_stride;
  uint32_t pad;
};

struct RepackParams {
  uint32_t M;
  uint32_t K;
  uint32_t nb;
  uint32_t dstride;
  uint32_t qstride;
  uint32_t pad;
};

struct GemvEncodeArgs {
  MTL::CommandBuffer* commandBuffer;
  MTL::ComputePipelineState* pipelineState;
  MTL::Buffer* wBuffer;
  NS::UInteger wOffset;
  MTL::Buffer* xBuffer;
  NS::UInteger xOffset;
  MTL::Buffer* yBuffer;
  NS::UInteger yOffset;
  const void* params;
  size_t params_size;
  uint32_t M;
  uint32_t rows_per_tg;
  uint32_t threads_per_tg;
  bool encoded;
};

// Runs on PyTorch's MPS dispatch queue; reports failure through `encoded`.
void encodeGemv(void* ctx) {
  auto* args = static_cast<GemvEncodeArgs*>(ctx);
  MTL::ComputeCommandEncoder* encoder = args->commandBuffer->computeCommandEncoder();
  if (encoder == nullptr) {
    return;
  }
  encoder->setComputePipelineState(args->pipelineState);
  encoder->setBuffer(args->wBuffer, args->wOffset, 0);
  encoder->setBuffer(args->xBuffer, args->xOffset, 1);
  encoder->setBuffer(args->yBuffer, args->yOffset, 2);
  encoder->setBytes(args->params, args->params_size, 3);

  const uint32_t grid_groups = (args->M + args->rows_per_tg - 1u) / args->rows_per_tg;
  if (grid_groups == 0u) {
    encoder->endEncoding();
    torch::mps::commit();
    args->encoded = true;
    return;
  }
  const MTL::Size grid = MTL::Size::Make(grid_groups, 1, 1);
  const MTL::Size tg = MTL::Size::Make(args->threads_per_tg, 1, 1);
  encoder->dispatchThreadgroups(grid, tg);
  encoder->endEncoding();

  torch::mps::commit();
  args->encoded = true;
}

MTL::Buffer* getMTLBuffer(const torch::Tensor& tensor) {
  return reinterpret_cast<MTL::Buffer*>(const_cast<void*>(tensor.storage().data()));
}

NS::String* makeNSString(const std::string& value) {
  return NS::String::string(value.c_str(), NS::StringEncoding::UTF8StringEncoding);
}

MTL::Library* loadLibrary(MTL::Device* device) {
  const char* errorMsg = nullptr;
  void* library = loadEmbeddedMetalLibrary(reinterpret_cast<void*>(device), &errorMsg);
  if (library == nullptr) {
    std::string msg = errorMsg ? errorMsg : "Unknown error";
    if (errorMsg) free(const_cast<char*>(errorMsg));
    TORCH_CHECK(false, "Failed to create Metal library from embedded data: ", msg);
  }
  if (errorMsg) {
    free(const_cast<char*>(errorMsg));
  }
  return reinterpret_cast<MTL::Library*>(library);
}

void run_gemv(const char* kernel_name, const torch::Tensor& x, const torch::Tensor& weight,
              torch::Tensor& out, const void* params, size_t params_size,
              uint32_t rows_per_tg, uint32_t threads_per_tg, uint32_t M) {
  TORCH_CHECK(x.device().is_mps(), "x must be an MPS tensor");
  TORCH_CHECK(weight.device().is_mps(), "weight must be an MPS tensor");
  TORCH_CHECK(out.device().is_mps(), "out must be an MPS tensor");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  TORCH_CHECK(x.scalar_type() == torch::kHalf, "x must be float16");
  TORCH_CHECK(weight.scalar_type() == torch::kUInt8, "weight must be uint8");
  TORCH_CHECK(out.scalar_type() == torch::kFloat, "out must be float32");

  MTL::Device* device = reinterpret_cast<MTL::Device*>(getMPSDevice());
  TORCH_CHECK(device != nullptr, "Failed to get MPS device");

  NS::SharedPtr<MTL::Library> library = NS::TransferPtr(loadLibrary(device));
  NS::SharedPtr<NS::String> name = NS::TransferPtr(makeNSString(kernel_name));
  NS::SharedPtr<MTL::Function> function = NS::TransferPtr(library->newFunction(name.get()));
  TORCH_CHECK(function.get() != nullptr, "Failed to create Metal function for ", kernel_name);

  NS::Error* pipelineError = nullptr;
  NS::SharedPtr<MTL::ComputePipelineState> pipelineState =
      NS::TransferPtr(device->newComputePipelineState(function.get(), &pipelineError));
  TORCH_CHECK(pipelineState.get() != nullptr,
              "Failed to create compute pipeline state: ",
              pipelineError ? pipelineError->localizedDescription()->utf8String() : "Unknown error");

  auto* wBuffer = getMTLBuffer(weight);
  auto* xBuffer = getMTLBuffer(x);
  auto* yBuffer = getMTLBuffer(out);
  TORCH_CHECK(wBuffer != nullptr && xBuffer != nullptr && yBuffer != nullptr,
              "Metal buffers are null");

  auto* commandBuffer = reinterpret_cast<MTL::CommandBuffer*>(torch::mps::get_command_buffer());
  TORCH_CHECK(commandBuffer != nullptr, "Failed to retrieve command buffer reference");
  auto serialQueue = static_cast<dispatch_queue_t>(torch::mps::get_dispatch_queue());

  GemvEncodeArgs args{
      commandBuffer,
      pipelineState.get(),
      wBuffer,
      static_cast<NS::UInteger>(weight.storage_offset() * weight.element_size()),
      xBuffer,
      static_cast<NS::UInteger>(x.storage_offset() * x.element_size()),
      yBuffer,
      static_cast<NS::UInteger>(out.storage_offset() * out.element_size()),
      params,
      params_size,
      M,
      rows_per_tg,
      threads_per_tg,
      false,
  };
  dispatch_sync_f(serialQueue, &args, encodeGemv);
  TORCH_CHECK(args.encoded, "Failed to create compute command encoder");
}

}  // namespace

void gemv_q4_0(torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& weight) {
  TORCH_CHECK(weight.dim() == 2, "weight must be [M, K/32*18] uint8");
  TORCH_CHECK(x.dim() == 1, "x must be [K] float16");
  const int64_t M = weight.size(0);
  const int64_t K = x.numel();
  TORCH_CHECK(M > 0 && K > 0 && K % 32 == 0, "M > 0 and K a positive multiple of 32");
  TORCH_CHECK(M <= UINT32_MAX && K <= UINT32_MAX, "M and K must fit uint32");
  TORCH_CHECK(weight.size(1) == (K / 32) * 18, "weight row bytes must be K/32*18");
  TORCH_CHECK(out.numel() == M, "out must have M elements");

  GemvParams params{};
  params.M = static_cast<uint32_t>(M);
  params.K = static_cast<uint32_t>(K);
  params.row_stride = static_cast<uint32_t>((K / 32) * 18);
  params.pad = 0;
  run_gemv("gemv_q4_0", x, weight, out, &params, sizeof(params), 4, 128,
           static_cast<uint32_t>(M));
}

void gemv_q4_0_repacked(torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& weight) {
  TORCH_CHECK(weight.dim() == 2, "weight must be [M, rowbytes] uint8");
  TORCH_CHECK(x.dim() == 1, "x must be [K] float16");
  const int64_t M = weight.size(0);
  const int64_t K = x.numel();
  TORCH_CHECK(M > 0 && K > 0 && K % 32 == 0, "M > 0 and K a positive multiple of 32");
  TORCH_CHECK(M <= UINT32_MAX && K <= UINT32_MAX, "M and K must fit uint32");
  const int64_t nb = K / 32;
  const int64_t dstride = ((nb * 2 + 15) / 16) * 16;
  const int64_t qstride = nb * 16;
  TORCH_CHECK(weight.size(1) == dstride + qstride, "weight row bytes must be dstride + nb*16");
  TORCH_CHECK(out.numel() == M, "out must have M elements");

  RepackParams params{};
  params.M = static_cast<uint32_t>(M);
  params.K = static_cast<uint32_t>(K);
  params.nb = static_cast<uint32_t>(nb);
  params.dstride = static_cast<uint32_t>(dstride);
  params.qstride = static_cast<uint32_t>(qstride);
  params.pad = 0;
  run_gemv("gemv_q4_0_repacked", x, weight, out, &params, sizeof(params), 8, 256,
           static_cast<uint32_t>(M));
}
