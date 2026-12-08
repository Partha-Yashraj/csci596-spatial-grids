#ifndef RDF_H
#define RDF_H

#include <math.h>
#include <stddef.h>

#if defined(__CUDACC__) || defined(__CUDA__)
#define RDF_HOST_DEVICE __host__ __device__
#else
#define RDF_HOST_DEVICE
#endif

typedef struct {
    double coordinate[3];
} Particle;

typedef unsigned long long HistogramCount;

typedef struct {
    double box[3];
    double cutoff;
    double cutoff_squared;
    size_t bins;
} RdfParameters;

typedef struct {
    Particle *particles;
    size_t count;
    RdfParameters parameters;
} RdfInput;

RDF_HOST_DEVICE static inline size_t pair_bin(
    const Particle *a, const Particle *b, const RdfParameters *parameters)
{
    double squared = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double delta = fabs(a->coordinate[axis] - b->coordinate[axis]);
        const double nearest = fmin(delta, parameters->box[axis] - delta);
        squared += nearest * nearest;
    }
    if (squared >= parameters->cutoff_squared) {
        return parameters->bins;
    }

    const size_t bin = (size_t)(sqrt(squared) / parameters->cutoff * (double)parameters->bins);
    // The square root can round up at the cutoff.
    return bin < parameters->bins ? bin : parameters->bins - 1;
}

#ifdef __cplusplus
extern "C" {
#endif

int load_rdf_input(RdfInput *input, const char *path, const char *cutoff, const char *bins);
void print_histogram(const HistogramCount *histogram, size_t bins);

#ifdef __cplusplus
}
#endif

#endif
