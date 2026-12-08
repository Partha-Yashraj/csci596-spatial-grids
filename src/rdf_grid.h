#ifndef RDF_GRID_H
#define RDF_GRID_H

#include "rdf.h"

#include <algorithm>
#include <cmath>
#include <vector>

struct GridShape {
    int cells[3];
    double width[3];
};

struct Cell {
    int x;
    int y;
    int z;
};

struct AxisNeighbors {
    int index[3];
    int count;
};

RDF_HOST_DEVICE static inline int cell_coordinate(double position, double width, int cells)
{
    const int index = static_cast<int>(position / width);
    return index < cells ? index : cells - 1;
}

RDF_HOST_DEVICE static inline Cell particle_cell(const Particle &particle, const GridShape &shape)
{
    return {
        cell_coordinate(particle.coordinate[0], shape.width[0], shape.cells[0]),
        cell_coordinate(particle.coordinate[1], shape.width[1], shape.cells[1]),
        cell_coordinate(particle.coordinate[2], shape.width[2], shape.cells[2])
    };
}

RDF_HOST_DEVICE static inline size_t cell_number(int x, int y, int z, const GridShape &shape)
{
    return (static_cast<size_t>(z) * shape.cells[1] + y) * shape.cells[0] + x;
}

RDF_HOST_DEVICE static inline AxisNeighbors adjacent_cells(int cell, int cells)
{
    const int next = cell + 1 == cells ? 0 : cell + 1;
    const int previous = cell == 0 ? cells - 1 : cell - 1;
    // With two cells, both directions wrap to the same neighbor.
    return {{cell, next, previous}, cells == 2 ? 2 : 3};
}

struct CellGrid {
    GridShape shape{};
    std::vector<Particle> particles;
    std::vector<size_t> offsets;
};

static inline CellGrid build_cell_grid(const RdfInput &input)
{
    CellGrid grid;
    // Wider cells are still valid and keep storage proportional to the particle count.
    const int axis_limit = std::max(2, static_cast<int>(std::ceil(std::cbrt(input.count))));
    size_t cell_count = 1;
    for (int axis = 0; axis < 3; ++axis) {
        const double length = input.parameters.box[axis];
        const double cutoff = input.parameters.cutoff;
        const double fitting_cells = std::floor(length / cutoff);
        int cells = static_cast<int>(std::min(fitting_cells, static_cast<double>(axis_limit)));
        if (cells > 2 && length / cells < cutoff) {
            --cells;
        }
        grid.shape.cells[axis] = cells;
        grid.shape.width[axis] = length / cells;
        cell_count *= cells;
    }

    grid.offsets.resize(cell_count + 1);
    std::vector<size_t> particle_cells(input.count);
    for (size_t i = 0; i < input.count; ++i) {
        const Cell cell = particle_cell(input.particles[i], grid.shape);
        const size_t id = cell_number(cell.x, cell.y, cell.z, grid.shape);
        particle_cells[i] = id;
        ++grid.offsets[id + 1];
    }
    for (size_t i = 1; i <= cell_count; ++i) {
        grid.offsets[i] += grid.offsets[i - 1];
    }

    std::vector<size_t> next_position = grid.offsets;
    grid.particles.resize(input.count);
    for (size_t i = 0; i < input.count; ++i) {
        grid.particles[next_position[particle_cells[i]]++] = input.particles[i];
    }
    return grid;
}

static inline HistogramCount grid_candidate_pairs(const CellGrid &grid)
{
    const GridShape &shape = grid.shape;
    HistogramCount total = 0;

    for (int z = 0; z < shape.cells[2]; ++z) {
        const AxisNeighbors nz = adjacent_cells(z, shape.cells[2]);
        for (int y = 0; y < shape.cells[1]; ++y) {
            const AxisNeighbors ny = adjacent_cells(y, shape.cells[1]);
            for (int x = 0; x < shape.cells[0]; ++x) {
                const size_t id = cell_number(x, y, z, shape);
                const HistogramCount size = grid.offsets[id + 1] - grid.offsets[id];
                if (size == 0) {
                    continue;
                }

                total += size * (size - 1) / 2;
                const AxisNeighbors nx = adjacent_cells(x, shape.cells[0]);
                for (int iz = 0; iz < nz.count; ++iz) {
                    for (int iy = 0; iy < ny.count; ++iy) {
                        for (int ix = 0; ix < nx.count; ++ix) {
                            const size_t neighbor = cell_number(
                                nx.index[ix], ny.index[iy], nz.index[iz], shape);
                            if (neighbor > id) {
                                total += size * (grid.offsets[neighbor + 1] - grid.offsets[neighbor]);
                            }
                        }
                    }
                }
            }
        }
    }
    return total;
}

#endif
