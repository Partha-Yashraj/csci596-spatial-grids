#include <cuda_runtime.h>

#include "rdf_grid.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check_cuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count)
    {
        if (count_ != 0) {
            check_cuda(cudaMalloc(&data_, bytes()), "cudaMalloc");
        }
    }

    ~DeviceBuffer()
    {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *data() const { return data_; }
    size_t bytes() const { return count_ * sizeof(T); }

    void upload(const T *host) const
    {
        check_cuda(cudaMemcpy(data_, host, bytes(), cudaMemcpyHostToDevice), "upload");
    }

    void download(T *host) const
    {
        check_cuda(cudaMemcpy(host, data_, bytes(), cudaMemcpyDeviceToHost), "download");
    }

private:
    T *data_ = nullptr;
    size_t count_;
};

class Event {
public:
    Event() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(event_); }

    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;

    void record() const { check_cuda(cudaEventRecord(event_), "cudaEventRecord"); }
    void wait() const { check_cuda(cudaEventSynchronize(event_), "cudaEventSynchronize"); }

    float milliseconds_since(const Event &start) const
    {
        float elapsed;
        check_cuda(cudaEventElapsedTime(&elapsed, start.event_, event_), "cudaEventElapsedTime");
        return elapsed;
    }

private:
    cudaEvent_t event_;
};

__device__ static void count_pair(const Particle *particles, size_t i, size_t j,
                                  const RdfParameters &parameters, HistogramCount *histogram)
{
    const size_t bin = pair_bin(&particles[i], &particles[j], &parameters);
    if (bin < parameters.bins) {
        atomicAdd(&histogram[bin], 1ULL);
    }
}

__global__ static void histogram_all_pairs(const Particle *particles, size_t count,
                                           RdfParameters parameters, HistogramCount *histogram)
{
    const size_t tiles = (count + blockDim.x - 1) / blockDim.x;
    for (size_t row = blockIdx.y; row < tiles; row += gridDim.y) {
        const size_t i = row * blockDim.y + threadIdx.y;
        if (i >= count) {
            continue;
        }
        for (size_t column = blockIdx.x; column < tiles; column += gridDim.x) {
            if (column < row) {
                continue;
            }
            const size_t j = column * blockDim.x + threadIdx.x;
            if (i < j && j < count) {
                count_pair(particles, i, j, parameters, histogram);
            }
        }
    }
}

__global__ static void histogram_cell_grid(const Particle *particles, size_t count,
                                           const size_t *offsets, GridShape shape,
                                           RdfParameters parameters, HistogramCount *histogram)
{
    const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = thread; i < count; i += stride) {
        const Cell cell = particle_cell(particles[i], shape);
        const AxisNeighbors nx = adjacent_cells(cell.x, shape.cells[0]);
        const AxisNeighbors ny = adjacent_cells(cell.y, shape.cells[1]);
        const AxisNeighbors nz = adjacent_cells(cell.z, shape.cells[2]);
        for (int z = 0; z < nz.count; ++z) {
            for (int y = 0; y < ny.count; ++y) {
                for (int x = 0; x < nx.count; ++x) {
                    const size_t neighbor = cell_number(nx.index[x], ny.index[y], nz.index[z], shape);
                    const size_t begin = offsets[neighbor] > i ? offsets[neighbor] : i + 1;
                    for (size_t j = begin; j < offsets[neighbor + 1]; ++j) {
                        count_pair(particles, i, j, parameters, histogram);
                    }
                }
            }
        }
    }
}

using Clock = std::chrono::steady_clock;

struct Timing {
    double grid_build_ms;
    float kernel_ms;
    double total_ms;
};

static Timing run_histogram(const RdfInput &input, bool use_grid, HistogramCount *histogram,
                            const Event &start, const Event &stop,
                            HistogramCount *candidates = nullptr)
{
    const auto begin = Clock::now();
    CellGrid grid;
    if (use_grid) {
        grid = build_cell_grid(input);
    }
    const double grid_build_ms = use_grid
        ? std::chrono::duration<double, std::milli>(Clock::now() - begin).count()
        : 0.0;

    float kernel_ms;
    {
        DeviceBuffer<Particle> particles(input.count);
        DeviceBuffer<size_t> offsets(grid.offsets.size());
        DeviceBuffer<HistogramCount> counts(input.parameters.bins);
        particles.upload(use_grid ? grid.particles.data() : input.particles);
        if (use_grid) {
            offsets.upload(grid.offsets.data());
        }
        check_cuda(cudaMemset(counts.data(), 0, counts.bytes()), "zero histogram");

        start.record();
        if (use_grid) {
            constexpr unsigned threads = 128;
            const auto blocks = static_cast<unsigned>(
                std::min<size_t>((input.count + threads - 1) / threads, 4096));
            histogram_cell_grid<<<blocks, threads>>>(
                particles.data(), input.count, offsets.data(), grid.shape,
                input.parameters, counts.data());
        } else {
            constexpr unsigned tile_width = 16;
            const auto tiles = static_cast<unsigned>(
                std::min<size_t>((input.count + tile_width - 1) / tile_width, 256));
            histogram_all_pairs<<<dim3(tiles, tiles), dim3(tile_width, tile_width)>>>(
                particles.data(), input.count, input.parameters, counts.data());
        }
        check_cuda(cudaGetLastError(), "launch histogram kernel");
        stop.record();
        stop.wait();
        counts.download(histogram);
        kernel_ms = stop.milliseconds_since(start);
    }

    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    if (candidates != nullptr) {
        const HistogramCount count = input.count;
        *candidates = use_grid ? grid_candidate_pairs(grid) : count * (count - 1) / 2;
    }
    return {grid_build_ms, kernel_ms, total_ms};
}

static int parse_repetitions(const char *argument)
{
    char *end;
    const long repetitions = std::strtol(argument, &end, 10);
    if (end == argument || *end != '\0' || repetitions < 1 || repetitions >= INT_MAX) {
        throw std::runtime_error("Repetitions must be a positive integer.");
    }
    return static_cast<int>(repetitions);
}

int main(int argc, char **argv)
{
    if ((argc != 5 && argc != 6) ||
        (std::strcmp(argv[1], "all") != 0 && std::strcmp(argv[1], "grid") != 0)) {
        std::fprintf(stderr, "Usage: %s {all|grid} SNAPSHOT CUTOFF BINS [REPEATS]\n", argv[0]);
        return EXIT_FAILURE;
    }

    try {
        const int repetitions = argc == 6 ? parse_repetitions(argv[5]) : 1;
        RdfInput input;
        if (!load_rdf_input(&input, argv[2], argv[3], argv[4])) {
            return EXIT_FAILURE;
        }
        const std::unique_ptr<Particle, decltype(&std::free)> particles(input.particles, &std::free);
        std::vector<HistogramCount> histogram(input.parameters.bins);
        const Event start;
        const Event stop;

        const bool use_grid = std::strcmp(argv[1], "grid") == 0;
        HistogramCount candidates;
        run_histogram(input, use_grid, histogram.data(), start, stop, &candidates);
        std::fputs("method,particles,cutoff,repetition,candidate_pairs,grid_build_ms,kernel_ms,total_ms\n", stderr);
        for (int repetition = 1; repetition <= repetitions; ++repetition) {
            const Timing timing = run_histogram(input, use_grid, histogram.data(), start, stop);
            std::fprintf(stderr, "%s,%zu,%.12g,%d,%llu,%.6f,%.6f,%.6f\n", argv[1],
                         input.count, input.parameters.cutoff, repetition, candidates,
                         timing.grid_build_ms, timing.kernel_ms, timing.total_ms);
        }
        print_histogram(histogram.data(), histogram.size());
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
