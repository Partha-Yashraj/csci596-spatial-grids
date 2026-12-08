#include "rdf.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static Particle *read_snapshot(const char *path, double box[3], size_t *count)
{
    FILE *input = fopen(path, "r");
    if (input == NULL) {
        perror(path);
        return NULL;
    }

    Particle *particles = NULL;
    size_t n;
    if (fscanf(input, "%lf %lf %lf %zu", &box[0], &box[1], &box[2], &n) != 4
        || n == 0 || n > SIZE_MAX / sizeof(*particles)) {
        fprintf(stderr, "%s: invalid snapshot header\n", path);
        fclose(input);
        return NULL;
    }

    for (int axis = 0; axis < 3; ++axis) {
        if (!isfinite(box[axis]) || box[axis] <= 0.0) {
            fprintf(stderr, "%s: box lengths must be finite and positive\n", path);
            fclose(input);
            return NULL;
        }
    }

    particles = malloc(n * sizeof(*particles));
    if (particles == NULL) {
        perror("allocating particles");
        fclose(input);
        return NULL;
    }

    for (size_t i = 0; i < n; ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            double coordinate;
            if (fscanf(input, "%lf", &coordinate) != 1 || !isfinite(coordinate)) {
                fprintf(stderr, "%s: invalid coordinate on particle %zu\n", path, i + 1);
                free(particles);
                fclose(input);
                return NULL;
            }
            coordinate = fmod(coordinate, box[axis]);
            particles[i].coordinate[axis] = coordinate < 0.0 ? coordinate + box[axis] : coordinate;
        }
    }

    fclose(input);
    *count = n;
    return particles;
}

int load_rdf_input(RdfInput *input, const char *path, const char *cutoff_text, const char *bin_text)
{
    RdfParameters *parameters = &input->parameters;
    char *end;
    errno = 0;
    parameters->cutoff = strtod(cutoff_text, &end);
    parameters->cutoff_squared = parameters->cutoff * parameters->cutoff;
    if (end == cutoff_text || *end != '\0' || errno == ERANGE || parameters->cutoff <= 0.0
        || !isfinite(parameters->cutoff_squared) || parameters->cutoff_squared == 0.0) {
        fputs("Cutoff must be a positive distance with a representable square.\n", stderr);
        return 0;
    }

    errno = 0;
    const uintmax_t bins = strtoumax(bin_text, &end, 10);
    if (bin_text[0] < '0' || bin_text[0] > '9' || *end != '\0' || errno == ERANGE
        || bins == 0 || bins > SIZE_MAX / sizeof(HistogramCount)) {
        fputs("Bin count must be a positive integer.\n", stderr);
        return 0;
    }
    parameters->bins = (size_t)bins;

    input->particles = read_snapshot(path, parameters->box, &input->count);
    if (input->particles == NULL) {
        return 0;
    }

    const double *box = parameters->box;
    if (parameters->cutoff > 0.5 * fmin(box[0], fmin(box[1], box[2]))) {
        fputs("Cutoff must be at most half the shortest box length.\n", stderr);
        free(input->particles);
        input->particles = NULL;
        return 0;
    }
    return 1;
}

void print_histogram(const HistogramCount *histogram, size_t bins)
{
    puts("bin,count");
    for (size_t bin = 0; bin < bins; ++bin) {
        printf("%zu,%llu\n", bin, histogram[bin]);
    }
}
