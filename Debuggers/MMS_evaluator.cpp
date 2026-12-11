#include "MMS_evaluator.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace
{
    const double pi = 3.14159265358979323846;
}

//---------------------------------------------------------------------------------------------------------------------------------
// construction
//---------------------------------------------------------------------------------------------------------------------------------

MMS_evaluator::MMS_evaluator(const configuration &config, double streamfunction_amplitude, double pressure_amplitude_in)
:   amplitude(streamfunction_amplitude),
    pressure_amplitude(pressure_amplitude_in),
    density(config.density),
    viscosity(config.dynamic_viscosity),
    cells{ config.cells_x, config.cells_y, config.cells_z },
    length{ config.WIDTH, config.HEIGHT, config.DEPTH }
{
    //------------------------------------------------ validation (before any GPU work)
    std::ostringstream problems;

    const char *axis[3] = { "x", "y", "z" };
    const float cell_side[3] = { config.cell_side_x, config.cell_side_y, config.cell_side_z };

    for (int d = 0; d < 3; d++)
    {
        if (cells[d] <= 0)
            problems << "  cells_" << axis[d] << " must be > 0 (is " << cells[d] << ")\n";

        if (!std::isfinite(length[d]) || length[d] <= 0.0)
            problems << "  domain length along " << axis[d] << " (WIDTH / HEIGHT / DEPTH) must be > 0 (is " << length[d] << ")\n";

        // the solver takes h from cell_side_*, the hierarchy from length / cells: they must be the same grid
        if (cells[d] > 0 && length[d] > 0.0 && std::abs(cell_side[d] - length[d] / cells[d]) > 1e-5 * (length[d] / cells[d]))
            problems << "  cell_side_" << axis[d] << " (" << cell_side[d] << ") != domain length / cells (" << length[d] / cells[d] << ")\n";
    }

    if (!std::isfinite(density) || density <= 0.0)
        problems << "  density must be > 0 (is " << density << ")\n";

    if (!std::isfinite(viscosity) || viscosity <= 0.0)
        problems << "  dynamic_viscosity must be > 0 (is " << viscosity << ")\n";

    if (!std::isfinite(amplitude))
        problems << "  streamfunction amplitude A must be finite (is " << amplitude << ")\n";

    if (!std::isfinite(pressure_amplitude))
        problems << "  pressure amplitude P0 must be finite (is " << pressure_amplitude << ")\n";

    const std::string text = problems.str();

    if (!text.empty())
        throw std::invalid_argument("MMS: invalid parameters:\n" + text);

    for (int d = 0; d < 3; d++)
        spacing[d] = length[d] / cells[d];

    //------------------------------------------------ volume-integrated momentum sources  S = f(face centre) V
    const double volume = spacing[0] * spacing[1] * spacing[2];

    for (int component = 0; component < 3; component++)
    {
        std::vector<float> source(velocity_count(component), 0.0f);         // wall-normal DOFs stay 0

        for_each_interior_face(component, [&](size_t index, double X, double Y, double Z)
        {
            source[index] = (float)(exact_forcing(component, X, Y, Z) * volume);
        });

        glGenBuffers(1, &sources[component]);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, sources[component]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(source.size() * sizeof(float)), source.data(), GL_STATIC_DRAW);
    }
}

MMS_evaluator::~MMS_evaluator()
{
    glDeleteBuffers(3, sources);        // names that are 0 are ignored
}

//---------------------------------------------------------------------------------------------------------------------------------
// exact solution
//---------------------------------------------------------------------------------------------------------------------------------

void MMS_evaluator::quartic_shapes(double X, double Y, double Z, double shapes[3][4])
{
    const double s[3] = { X, Y, Z };

    for (int d = 0; d < 3; d++)
    {
        shapes[d][0] = s[d] * s[d] * (1.0 - s[d]) * (1.0 - s[d]);
        shapes[d][1] = 2.0 * s[d] * (1.0 - s[d]) * (1.0 - 2.0 * s[d]);
        shapes[d][2] = 12.0 * s[d] * s[d] - 12.0 * s[d] + 2.0;
        shapes[d][3] = 24.0 * s[d] - 12.0;
    }
}

double MMS_evaluator::phi_derivative(const double shapes[3][4], int d1, int d2, int d3) const
{
    int order[3] = { 0, 0, 0 };

    if (d1 >= 0) order[d1]++;
    if (d2 >= 0) order[d2]++;
    if (d3 >= 0) order[d3]++;

    double value = 1.0;

    for (int d = 0; d < 3; d++)
    {
        value *= shapes[d][order[d]];

        for (int n = 0; n < order[d]; n++)
            value /= length[d];                 // d/dx = (1 / Lx) d/dX
    }

    return value;
}

// u_i = A (d_{i+1} Phi - d_{i+2} Phi)
double MMS_evaluator::exact_velocity(int component, double X, double Y, double Z) const
{
    double shapes[3][4];
    quartic_shapes(X, Y, Z, shapes);

    const int a = (component + 1) % 3;
    const int b = (component + 2) % 3;

    return amplitude * (phi_derivative(shapes, a, -1, -1) - phi_derivative(shapes, b, -1, -1));
}

double MMS_evaluator::exact_pressure(double X, double Y, double Z) const
{
    return pressure_amplitude * std::sin(2.0 * pi * X) * std::sin(2.0 * pi * Y) * std::sin(2.0 * pi * Z);
}

// f_i = rho sum_j u_j d_j u_i + d_i p - mu lap(u_i)
double MMS_evaluator::exact_forcing(int component, double X, double Y, double Z) const
{
    double shapes[3][4];
    quartic_shapes(X, Y, Z, shapes);

    const int i = component;
    const int a = (i + 1) % 3;
    const int b = (i + 2) % 3;

    double convection = 0.0;
    double laplacian = 0.0;

    for (int j = 0; j < 3; j++)
    {
        const int ja = (j + 1) % 3;
        const int jb = (j + 2) % 3;

        const double u_j = amplitude * (phi_derivative(shapes, ja, -1, -1) - phi_derivative(shapes, jb, -1, -1));
        const double du_i_dj = amplitude * (phi_derivative(shapes, j, a, -1) - phi_derivative(shapes, j, b, -1));
        const double d2u_i_dj2 = amplitude * (phi_derivative(shapes, j, j, a) - phi_derivative(shapes, j, j, b));

        convection += u_j * du_i_dj;
        laplacian += d2u_i_dj2;
    }

    // d_i p = (2 pi P0 / L_i) cos(2 pi X_i) * sin(...) * sin(...)
    const double s[3] = { X, Y, Z };
    double pressure_gradient = 2.0 * pi * pressure_amplitude / length[i];

    for (int d = 0; d < 3; d++)
        pressure_gradient *= (d == i) ? std::cos(2.0 * pi * s[d]) : std::sin(2.0 * pi * s[d]);

    return density * convection + pressure_gradient - viscosity * laplacian;
}

//---------------------------------------------------------------------------------------------------------------------------------
// DOF layouts
//
// velocity component c lives on the c-faces: (N_c + 1) DOFs along c, N along the other two, index  k nx ny + j nx + i
// (u: (Nx+1) Ny Nz,  v: Nx (Ny+1) Nz,  w: Nx Ny (Nz+1) -- the projection / divergence / assembly kernels' layouts).
// Position: on the face (i / N) along c, at the cell centre ((i + 1/2) / N) along the other two. Wall-normal DOFs: index 0 and N_c
// along c.
//---------------------------------------------------------------------------------------------------------------------------------

size_t MMS_evaluator::velocity_count(int component) const
{
    size_t count = 1;

    for (int d = 0; d < 3; d++)
        count *= (size_t)(cells[d] + (d == component ? 1 : 0));

    return count;
}

size_t MMS_evaluator::pressure_count() const
{
    return (size_t)cells[0] * cells[1] * cells[2];
}

template <typename Visitor>
void MMS_evaluator::for_each_interior_face(int component, Visitor visit) const
{
    int n[3];
    for (int d = 0; d < 3; d++)
        n[d] = cells[d] + (d == component ? 1 : 0);

    int begin[3] = { 0, 0, 0 };
    int end[3] = { n[0], n[1], n[2] };

    begin[component] = 1;                       // skip the wall-normal DOFs 0 and N_c
    end[component] = n[component] - 1;

    double offset[3] = { 0.5, 0.5, 0.5 };
    offset[component] = 0.0;

    for (int k = begin[2]; k < end[2]; k++)
        for (int j = begin[1]; j < end[1]; j++)
            for (int i = begin[0]; i < end[0]; i++)
            {
                const size_t index = (size_t)k * n[0] * n[1] + (size_t)j * n[0] + i;

                visit(index, (i + offset[0]) / cells[0], (j + offset[1]) / cells[1], (k + offset[2]) / cells[2]);
            }
}

//---------------------------------------------------------------------------------------------------------------------------------
// GPU transfers
//---------------------------------------------------------------------------------------------------------------------------------

std::vector<float> MMS_evaluator::read_buffer(GLuint buffer, size_t count)
{
    std::vector<float> data(count);

    // shader writes (solver kernels) -> CPU read back
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(count * sizeof(float)), data.data());

    return data;
}

void MMS_evaluator::write_buffer(GLuint buffer, const std::vector<float> &data)
{
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(data.size() * sizeof(float)), data.data());
}

void MMS_evaluator::write_exact_solution(GLuint u_field, GLuint v_field, GLuint w_field, GLuint pressure_field) const
{
    const GLuint velocity_fields[3] = { u_field, v_field, w_field };

    for (int component = 0; component < 3; component++)
    {
        std::vector<float> velocity(velocity_count(component), 0.0f);        // wall-normal DOFs stay exactly 0

        for_each_interior_face(component, [&](size_t index, double X, double Y, double Z)
        {
            velocity[index] = (float)exact_velocity(component, X, Y, Z);
        });

        write_buffer(velocity_fields[component], velocity);
    }

    std::vector<float> pressure(pressure_count());

    for (int k = 0; k < cells[2]; k++)
        for (int j = 0; j < cells[1]; j++)
            for (int i = 0; i < cells[0]; i++)
                pressure[(size_t)k * cells[0] * cells[1] + (size_t)j * cells[0] + i] =
                    (float)exact_pressure((i + 0.5) / cells[0], (j + 0.5) / cells[1], (k + 0.5) / cells[2]);

    write_buffer(pressure_field, pressure);
}

//---------------------------------------------------------------------------------------------------------------------------------
// errors
//---------------------------------------------------------------------------------------------------------------------------------

MMS_error_report MMS_evaluator::compute_errors(GLuint u_field, GLuint v_field, GLuint w_field, GLuint pressure_field) const
{
    MMS_error_report report;
    report.h = std::max({ spacing[0], spacing[1], spacing[2] });

    //------------------------------------------------ velocities (interior faces)
    const GLuint velocity_fields[3] = { u_field, v_field, w_field };
    MMS_norms *velocity_norms[3] = { &report.u, &report.v, &report.w };

    for (int component = 0; component < 3; component++)
    {
        const std::vector<float> numerical = read_buffer(velocity_fields[component], velocity_count(component));

        double sum_squared = 0.0;
        double maximum = 0.0;
        size_t count = 0;

        for_each_interior_face(component, [&](size_t index, double X, double Y, double Z)
        {
            const double error = numerical[index] - exact_velocity(component, X, Y, Z);

            sum_squared += error * error;
            maximum = std::max(maximum, std::abs(error));
            count++;
        });

        velocity_norms[component]->L2 = (count > 0) ? std::sqrt(sum_squared / count) : 0.0;
        velocity_norms[component]->Linf = maximum;
    }

    //------------------------------------------------ pressure (cell centres), the mean of both fields removed
    const std::vector<float> numerical = read_buffer(pressure_field, pressure_count());
    std::vector<double> exact(pressure_count());

    double numerical_mean = 0.0;
    double exact_mean = 0.0;

    for (int k = 0; k < cells[2]; k++)
        for (int j = 0; j < cells[1]; j++)
            for (int i = 0; i < cells[0]; i++)
            {
                const size_t index = (size_t)k * cells[0] * cells[1] + (size_t)j * cells[0] + i;

                exact[index] = exact_pressure((i + 0.5) / cells[0], (j + 0.5) / cells[1], (k + 0.5) / cells[2]);

                numerical_mean += numerical[index];
                exact_mean += exact[index];
            }

    numerical_mean /= (double)pressure_count();
    exact_mean /= (double)pressure_count();

    double sum_squared = 0.0;
    double maximum = 0.0;

    for (size_t index = 0; index < pressure_count(); index++)
    {
        const double error = (numerical[index] - numerical_mean) - (exact[index] - exact_mean);

        sum_squared += error * error;
        maximum = std::max(maximum, std::abs(error));
    }

    report.p.L2 = std::sqrt(sum_squared / (double)pressure_count());
    report.p.Linf = maximum;

    return report;
}

//---------------------------------------------------------------------------------------------------------------------------------
// printing
//---------------------------------------------------------------------------------------------------------------------------------

void MMS_evaluator::print_report(const MMS_error_report &report) const
{
    std::ostringstream out;
    out << std::scientific << std::setprecision(6);

    out << "[MMS] grid " << cells[0] << " x " << cells[1] << " x " << cells[2] << "  (h = " << report.h << ")\n";

    const char *names[4] = { "u", "v", "w", "p" };
    const MMS_norms *norms[4] = { &report.u, &report.v, &report.w, &report.p };

    for (int n = 0; n < 4; n++)
        out << "  " << names[n] << "  L2 = " << std::setw(13) << norms[n]->L2 << "  Linf = " << std::setw(13) << norms[n]->Linf << '\n';

    std::cout << out.str();
}

void MMS_evaluator::print_observed_orders(const std::vector<MMS_error_report> &reports)
{
    if (reports.size() < 2)
        return;

    std::ostringstream out;
    out << std::fixed << std::setprecision(3);

    out << "[MMS] observed orders  log(e_coarse / e_fine) / log(h_coarse / h_fine)\n";

    auto order = [](double coarse, double fine, double h_ratio) -> std::string
    {
        if (coarse <= 0.0 || fine <= 0.0 || h_ratio <= 1.0)
            return "n/a";

        std::ostringstream value;
        value << std::fixed << std::setprecision(3) << std::log(coarse / fine) / std::log(h_ratio);
        return value.str();
    };

    const char *names[4] = { "u", "v", "w", "p" };

    for (size_t r = 1; r < reports.size(); r++)
    {
        const MMS_error_report &coarse = reports[r - 1];
        const MMS_error_report &fine = reports[r];
        const double h_ratio = coarse.h / fine.h;

        const MMS_norms *coarse_norms[4] = { &coarse.u, &coarse.v, &coarse.w, &coarse.p };
        const MMS_norms *fine_norms[4] = { &fine.u, &fine.v, &fine.w, &fine.p };

        out << "  h " << std::scientific << std::setprecision(4) << coarse.h << " -> " << fine.h << std::fixed << std::setprecision(3) << '\n';

        for (int n = 0; n < 4; n++)
            out << "    " << names[n] << "  L2 " << std::setw(7) << order(coarse_norms[n]->L2, fine_norms[n]->L2, h_ratio)
                << "   Linf " << std::setw(7) << order(coarse_norms[n]->Linf, fine_norms[n]->Linf, h_ratio) << '\n';
    }

    std::cout << out.str();
}
