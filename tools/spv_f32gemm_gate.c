// Runs one f32gemm SPIR-V variant on a Vulkan device and compares every output
// bit for bit with the uncontracted ascending-k CPU sum.
//
//   spv_f32gemm_gate VARIANT.spv M N K GRID_X GRID_Y
//
// The grid is an argument because it depends on the variant's tile extents;
// tools/vein_tune.py verify derives it from the tuning space's launch block.
// Outputs start as a NaN pattern and every buffer ends in a guard band, so an
// element that is never written, or a write past the end of y, also fails.
// Reads past the end of a or w are NOT detected unless they reach the result.
//
// Exit: 0 pass, 1 wrong result, 2 usage or I/O, 3 no usable device.
// Build: cc -O2 -ffp-contract=off tools/spv_f32gemm_gate.c -lvulkan
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define GUARD_WORDS 4096u
#define POISON 0x7fc0dead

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
    size_t words; // payload, without the guard band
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

static uint64_t rng = 0xF86E1u;
static float next_value(void) {
    rng += 0x9E3779B97F4A7C15u;
    uint64_t z = rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    z ^= z >> 31;
    return (float)((double)(z >> 11) / 9007199254740992.0 * 4.0 - 2.0);
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s VARIANT.spv M N K GRID_X GRID_Y\n", argv[0]);
        return 2;
    }
    uint32_t v[5];
    for (int i = 0; i < 5; i++) {
        char *end;
        unsigned long x = strtoul(argv[i + 2], &end, 10);
        if (*end || x == 0 || x > 4096) {
            fprintf(stderr, "bad dimension '%s' (1..4096)\n", argv[i + 2]);
            return 2;
        }
        v[i] = (uint32_t)x;
    }
    size_t m = v[0], n = v[1], k = v[2];

    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    uint32_t *code = size > 0 && size % 4 == 0 ? malloc((size_t)size) : NULL;
    if (!code || fread(code, 1, (size_t)size, f) != (size_t)size) {
        fprintf(stderr, "%s: not a SPIR-V module\n", argv[1]);
        return 2;
    }
    fclose(f);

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

    Buf b[4] = {make_buf(m * k), make_buf(n * k), make_buf(m * n), make_buf(3)};
    float *a = (float *)b[0].map, *w = (float *)b[1].map;
    for (size_t i = 0; i < m * k; i++) a[i] = next_value();
    for (size_t i = 0; i < n * k; i++) w[i] = next_value();
    memcpy(b[3].map, v, 12);

    VkDescriptorSetLayoutBinding lb[4];
    for (uint32_t i = 0; i < 4; i++)
        lb[i] = (VkDescriptorSetLayoutBinding){.binding = i,
                                               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                               .descriptorCount = 1,
                                               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo li = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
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
                  .pName = "k_f32gemm_kernel"},
        .layout = layout};
    VkPipeline pipe;
    vk(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe),
       "vkCreateComputePipelines");

    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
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
    for (uint32_t i = 0; i < 4; i++) {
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
    vkCmdDispatch(cb, v[3], v[4], 1);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &mb, 0, NULL, 0, NULL);
    vk(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                       .commandBufferCount = 1,
                       .pCommandBuffers = &cb};
    vk(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk(vkQueueWaitIdle(queue), "vkQueueWaitIdle");

    size_t bad = 0, unwritten = 0, guard = 0, first = SIZE_MAX;
    for (size_t r = 0; r < m; r++)
        for (size_t c = 0; c < n; c++) {
            float want = 0;
            for (size_t t = 0; t < k; t++) want = want + a[r * k + t] * w[c * k + t];
            uint32_t bits;
            memcpy(&bits, &want, 4);
            uint32_t got = b[2].map[r * n + c];
            if (got == bits) continue;
            if (got == POISON) unwritten++;
            if (first == SIZE_MAX) first = r * n + c;
            bad++;
        }
    for (size_t i = 0; i < GUARD_WORDS; i++)
        if (b[2].map[m * n + i] != POISON) guard++;
    int fail = bad || guard;
    printf("m=%zu n=%zu k=%zu bad=%zu/%zu unwritten=%zu guard=%zu", m, n, k, bad, m * n,
           unwritten, guard);
    if (first != SIZE_MAX) printf(" first=(%zu,%zu)", first / n, first % n);
    printf(" device=\"%s\" %s\n", props.deviceName, fail ? "FAIL" : "PASS");
    return fail;
}
