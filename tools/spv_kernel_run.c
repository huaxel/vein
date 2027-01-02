// Runs one generated Blood SPIR-V compute kernel on a Vulkan device and dumps
// its output buffer so tools/blood_fuzz_gpu.py can compare it word for word
// with its Python model.
//
//   spv_kernel_run MODULE.spv ENTRY GRID_X GRID_Y LOCAL_X WORDS INPUT.bin OUTPUT.bin
//
// The kernel ABI is fixed and shared with tools/hip_kernel_run.cpp:
//
//   @kernel("ENTRY") pub fn k(a: u64, out: u64, n: i32)
//
//   binding 0  input   WORDS i32 words (read)
//   binding 1  output  WORDS i32 words (written)
//   binding 2  scalar  one i32 holding WORDS
//
// The output payload starts as POISON and every buffer carries a guard band
// past its payload, so a slot the kernel never writes and a write past the end
// of the output are both visible to the caller.
//
// Exit: 0 the kernel ran and every guard band is intact, 1 a guard band was
// clobbered, 2 usage or I/O, 3 no usable device.
// Build: cc -O2 -ffp-contract=off tools/spv_kernel_run.c -lvulkan
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define GUARD_WORDS 64u
#define POISON 0x7fc0deadu

// Reported separately so a slow run can be attributed to the driver's shader
// compiler (pipeline_ms) or to the device (dispatch_ms) rather than guessed at.
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        fprintf(stderr, "%s: VkResult %d\n", what, (int)r);
        exit(3);
    }
}

static VkPhysicalDevice phys;
static VkDevice dev;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    uint32_t *map;
    size_t words;  // payload, without the guard band
} Buf;

static Buf make_buf(size_t words) {
    Buf b = {.words = words};
    size_t total = words + GUARD_WORDS;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             .size = total * 4,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
    vk(vkCreateBuffer(dev, &bi, NULL, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++)
        if ((req.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want)
            type = i;
    if (type == UINT32_MAX) {
        fprintf(stderr, "no host-coherent memory type\n");
        exit(3);
    }
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = req.size,
                               .memoryTypeIndex = type};
    vk(vkAllocateMemory(dev, &ai, NULL, &b.mem), "vkAllocateMemory");
    vk(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    vk(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, (void **)&b.map), "vkMapMemory");
    for (size_t i = 0; i < total; i++) b.map[i] = POISON;
    return b;
}

static unsigned long number(const char *s, unsigned long lo, unsigned long hi) {
    char *end;
    unsigned long x = strtoul(s, &end, 10);
    if (*s == 0 || *end != 0 || x < lo || x > hi) {
        fprintf(stderr, "bad number '%s' (want %lu..%lu)\n", s, lo, hi);
        exit(2);
    }
    return x;
}

int main(int argc, char **argv) {
    if (argc != 9) {
        fprintf(stderr,
                "usage: %s MODULE.spv ENTRY GRID_X GRID_Y LOCAL_X WORDS IN.bin OUT.bin\n",
                argv[0]);
        return 2;
    }
    const char *entry = argv[2];
    uint32_t gx = (uint32_t)number(argv[3], 1, 65535);
    uint32_t gy = (uint32_t)number(argv[4], 1, 65535);
    uint32_t lx = (uint32_t)number(argv[5], 1, 1024);
    size_t words = (size_t)number(argv[6], 1, 1u << 20);
    (void)lx;  // the entry point's own LocalSize decides the workgroup shape

    uint32_t *input = malloc(words * 4);
    if (!input) {
        fprintf(stderr, "out of memory\n");
        return 2;
    }
    FILE *f = fopen(argv[7], "rb");
    if (!f) {
        perror(argv[7]);
        return 2;
    }
    size_t got = fread(input, 4, words, f);
    fclose(f);
    if (got != words) {
        fprintf(stderr, "%s: expected %zu words, read %zu\n", argv[7], words, got);
        return 2;
    }

    FILE *mf = fopen(argv[1], "rb");
    if (!mf) {
        perror(argv[1]);
        return 2;
    }
    fseek(mf, 0, SEEK_END);
    long size = ftell(mf);
    rewind(mf);
    uint32_t *code = size > 0 && size % 4 == 0 ? malloc((size_t)size) : NULL;
    if (!code || fread(code, 1, (size_t)size, mf) != (size_t)size) {
        fprintf(stderr, "%s: not a SPIR-V module\n", argv[1]);
        return 2;
    }
    fclose(mf);

    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                .pApplicationInfo = &app};
    VkInstance inst;
    vk(vkCreateInstance(&ici, NULL, &inst), "vkCreateInstance");
    uint32_t count = 1;
    VkResult er = vkEnumeratePhysicalDevices(inst, &count, &phys);
    if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || count == 0) {
        fprintf(stderr, "no Vulkan device\n");
        return 3;
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);

    uint32_t families = 16, family = UINT32_MAX;
    VkQueueFamilyProperties qp[16];
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, qp);
    for (uint32_t i = 0; i < families && family == UINT32_MAX; i++)
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) family = i;
    if (family == UINT32_MAX) {
        fprintf(stderr, "no compute queue\n");
        return 3;
    }
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .shaderInt8 = VK_TRUE};
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12,
        .variablePointersStorageBuffer = VK_TRUE,
        .variablePointers = VK_TRUE};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                    .pNext = &f11,
                                    .features = {.shaderInt64 = VK_TRUE}};
    float prio = 1;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                   .queueFamilyIndex = family,
                                   .queueCount = 1,
                                   .pQueuePriorities = &prio};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                              .pNext = &f2,
                              .queueCreateInfoCount = 1,
                              .pQueueCreateInfos = &qci};
    vk(vkCreateDevice(phys, &dci, NULL, &dev), "vkCreateDevice");
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);

    Buf b[3] = {make_buf(words), make_buf(words), make_buf(1)};
    memcpy(b[0].map, input, words * 4);
    b[2].map[0] = (uint32_t)words;
    free(input);

    VkDescriptorSetLayoutBinding lb[3];
    for (uint32_t i = 0; i < 3; i++)
        lb[i] = (VkDescriptorSetLayoutBinding){.binding = i,
                                               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                               .descriptorCount = 1,
                                               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo li = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = lb};
    VkDescriptorSetLayout dsl;
    vk(vkCreateDescriptorSetLayout(dev, &li, NULL, &dsl), "vkCreateDescriptorSetLayout");
    VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                      .setLayoutCount = 1,
                                      .pSetLayouts = &dsl};
    VkPipelineLayout layout;
    vk(vkCreatePipelineLayout(dev, &pli, NULL, &layout), "vkCreatePipelineLayout");
    VkShaderModuleCreateInfo smi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = (size_t)size,
                                    .pCode = code};
    VkShaderModule module;
    vk(vkCreateShaderModule(dev, &smi, NULL, &module), "vkCreateShaderModule");
    VkComputePipelineCreateInfo cpi = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = module,
                  .pName = entry},
        .layout = layout};
    VkPipeline pipe;
    fprintf(stderr, "phase=create-pipeline\n");
    fflush(stderr);
    const double started_pipeline = now_ms();
    vk(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe),
       "vkCreateComputePipelines");
    const double pipeline_ms = now_ms() - started_pipeline;

    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                      .maxSets = 1,
                                      .poolSizeCount = 1,
                                      .pPoolSizes = &ps};
    VkDescriptorPool dp;
    vk(vkCreateDescriptorPool(dev, &dpi, NULL, &dp), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo dai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                       .descriptorPool = dp,
                                       .descriptorSetCount = 1,
                                       .pSetLayouts = &dsl};
    VkDescriptorSet set;
    vk(vkAllocateDescriptorSets(dev, &dai, &set), "vkAllocateDescriptorSets");
    for (uint32_t i = 0; i < 3; i++) {
        VkDescriptorBufferInfo info = {b[i].buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wr = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                   .dstSet = set,
                                   .dstBinding = i,
                                   .descriptorCount = 1,
                                   .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                   .pBufferInfo = &info};
        vkUpdateDescriptorSets(dev, 1, &wr, 0, NULL);
    }

    VkCommandPoolCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .queueFamilyIndex = family};
    VkCommandPool cp;
    vk(vkCreateCommandPool(dev, &cpci, NULL, &cp), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                       .commandPool = cp,
                                       .commandBufferCount = 1};
    VkCommandBuffer cb;
    vk(vkAllocateCommandBuffers(dev, &cai, &cb), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
    vkCmdDispatch(cb, gx, gy, 1);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &mb, 0, NULL, 0, NULL);
    vk(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                       .commandBufferCount = 1,
                       .pCommandBuffers = &cb};
    fprintf(stderr, "phase=dispatch\n");
    fflush(stderr);
    const double started_dispatch = now_ms();
    vk(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    const double dispatch_ms = now_ms() - started_dispatch;

    size_t guard = 0;
    for (uint32_t i = 0; i < 3; i++)
        for (size_t g = 0; g < GUARD_WORDS; g++)
            if (b[i].map[b[i].words + g] != POISON) guard++;

    FILE *of = fopen(argv[8], "wb");
    if (!of) {
        perror(argv[8]);
        return 2;
    }
    if (fwrite(b[1].map, 4, words, of) != words) {
        fprintf(stderr, "%s: short write\n", argv[8]);
        return 2;
    }
    fclose(of);

    printf("device=\"%s\" words=%zu guard=%zu pipeline_ms=%.1f dispatch_ms=%.1f\n",
           props.deviceName, words, guard, pipeline_ms, dispatch_ms);
    return guard ? 1 : 0;
}
