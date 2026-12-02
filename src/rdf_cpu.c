#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    double coordinate[3];
} Particle;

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

    for (size_t axis = 0; axis < 3; ++axis) {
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
        for (size_t axis = 0; axis < 3; ++axis) {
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

static double distance_squared(const Particle *a, const Particle *b, const double box[3])
{
    double squared = 0.0;
    for (size_t axis = 0; axis < 3; ++axis) {
        double delta = fabs(a->coordinate[axis] - b->coordinate[axis]);
        delta = fmin(delta, box[axis] - delta);
        squared += delta * delta;
    }
    return squared;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "Usage: %s SNAPSHOT CUTOFF BINS\n", argv[0]);
        return EXIT_FAILURE;
    }

    char *end;
    errno = 0;
    const double cutoff = strtod(argv[2], &end);
    const double cutoff_squared = cutoff * cutoff;
    if (end == argv[2] || *end != '\0' || errno == ERANGE || cutoff <= 0.0
        || !isfinite(cutoff_squared) || cutoff_squared == 0.0) {
        fputs("Cutoff must be a positive distance with a representable square.\n", stderr);
        return EXIT_FAILURE;
    }

    errno = 0;
    const uintmax_t parsed_bins = strtoumax(argv[3], &end, 10);
    if (argv[3][0] < '0' || argv[3][0] > '9' || *end != '\0' || errno == ERANGE
        || parsed_bins == 0 || parsed_bins > SIZE_MAX / sizeof(uint64_t)) {
        fputs("Bin count must be a positive integer.\n", stderr);
        return EXIT_FAILURE;
    }
    const size_t bins = (size_t)parsed_bins;

    double box[3];
    size_t count;
    Particle *particles = read_snapshot(argv[1], box, &count);
    if (particles == NULL) {
        return EXIT_FAILURE;
    }
    if (cutoff > 0.5 * fmin(box[0], fmin(box[1], box[2]))) {
        fputs("Cutoff must be at most half the shortest box length.\n", stderr);
        free(particles);
        return EXIT_FAILURE;
    }

    uint64_t *histogram = calloc(bins, sizeof(*histogram));
    if (histogram == NULL) {
        perror("allocating histogram");
        free(particles);
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < count; ++i) {
        for (size_t j = i + 1; j < count; ++j) {
            const double squared = distance_squared(&particles[i], &particles[j], box);
            if (squared < cutoff_squared) {
                const size_t bin = (size_t)(sqrt(squared) / cutoff * (double)bins);
                // Rounding at the upper edge can produce an index one past the last bin.
                ++histogram[bin < bins ? bin : bins - 1];
            }
        }
    }

    puts("bin,count");
    for (size_t bin = 0; bin < bins; ++bin) {
        printf("%zu,%" PRIu64 "\n", bin, histogram[bin]);
    }

    free(histogram);
    free(particles);
    return EXIT_SUCCESS;
}
