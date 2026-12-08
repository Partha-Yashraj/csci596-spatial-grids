#include "rdf.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "Usage: %s SNAPSHOT CUTOFF BINS\n", argv[0]);
        return EXIT_FAILURE;
    }

    RdfInput input;
    if (!load_rdf_input(&input, argv[1], argv[2], argv[3])) {
        return EXIT_FAILURE;
    }

    const size_t bins = input.parameters.bins;
    HistogramCount *histogram = calloc(bins, sizeof(*histogram));
    if (histogram == NULL) {
        perror("allocating histogram");
        free(input.particles);
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < input.count; ++i) {
        for (size_t j = i + 1; j < input.count; ++j) {
            const size_t bin = pair_bin(&input.particles[i], &input.particles[j], &input.parameters);
            if (bin < bins) {
                ++histogram[bin];
            }
        }
    }

    print_histogram(histogram, bins);
    free(histogram);
    free(input.particles);
    return EXIT_SUCCESS;
}
