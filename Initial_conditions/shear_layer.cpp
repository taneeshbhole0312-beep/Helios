#include "shear_layer.hpp"

#include <cmath>
#include <vector>

static float stream_func_dy(
    float x,
    float y,
    float u_Not,
    float shear_distance,
    float epsilon,
    float num_of_waves,
    float HEIGHT,
    float WIDTH)
{
    const float pi = 3.14159265358979323846f;
    const float dy = y - HEIGHT / 2.0f;
    const float wave_number = 2.0f * pi * num_of_waves / WIDTH;

    const float gaussian = std::exp(
        -(dy * dy) / (2.0f * shear_distance * shear_distance));

    const float first_term =
        -u_Not * std::tanh(dy / shear_distance);

    const float second_term =
        -epsilon * u_Not * (dy / shear_distance)
        * std::cos(wave_number * x) * gaussian;

    return first_term + second_term;
}

static float stream_func_dx(
    float x,
    float y,
    float u_Not,
    float shear_distance,
    float epsilon,
    float num_of_waves,
    float HEIGHT,
    float WIDTH)
{
    const float pi = 3.14159265358979323846f;
    const float dy = y - HEIGHT / 2.0f;
    const float wave_number = 2.0f * pi * num_of_waves / WIDTH;

    const float gaussian = std::exp(
        -(dy * dy) / (2.0f * shear_distance * shear_distance));

    // v = -d(psi)/dx
    const float v =
        epsilon * u_Not * shear_distance * wave_number
        * std::sin(wave_number * x) * gaussian;

    return v;
}

void initialize_shear_layer(const MultigridHierarchy &hierarchy, const staggered_vector_field &velocity)
{
    const int cells_x = hierarchy.level(0).cells_x;
    const int cells_y = hierarchy.level(0).cells_y;
    const int cells_z = hierarchy.level(0).cells_z;

    float WIDTH = hierarchy.domain_size_x();
    float HEIGHT = hierarchy.domain_size_y();
    float cell_side_x = hierarchy.domain_size_x() / (float)cells_x;
    float cell_side_y = hierarchy.domain_size_y() / (float)cells_y;

    //---------------------------------------------------------------- u (vx):  (cells_x + 1) * cells_y * cells_z
    std::vector<float> vx((cells_x + 1) * cells_y * cells_z, 0.0);

    for (int i = 0; i < (cells_z); i++)
    {
        for (int j = 0; j < (cells_y); j++)
        {
            for (int k = 0; k < (cells_x + 1); k++)
            {
                if (k == 0 || k == cells_x)
                    continue;

                int idx = i * ((cells_x + 1) * cells_y) + (j * (cells_x + 1)) + k;

                // float relative_to_center_face_y = ((float(j) + 0.5f) * cell_side_y) - (HEIGHT / 2);

                // float input = 3.1415 * 2.0 * (((float)j + 0.5f) * cell_side_y) / HEIGHT;

                float y = ((float)j + 0.5f) * cell_side_y;
                float x = ((float)k) * cell_side_x;

                vx[idx] = stream_func_dy(x, y, 100.0f, 45.0f, 0.02, 20.0f, HEIGHT, WIDTH);
                // vx[idx] = 0.0;
            }
        }
    }

    //---------------------------------------------------------------- v (vy):  cells_x * (cells_y + 1) * cells_z
    std::vector<float> vy((cells_y + 1) * cells_x * cells_z, 0.0);
    const float U_ref = 10.0f;  // m/s

    for (int i = 0; i < (cells_z); i++)
    {
        for (int j = 0; j < (cells_y + 1); j++)
        {
            if(j == 0 || j == cells_y)
                continue;

            for (int k = 0; k < (cells_x); k++)
            {
                int idx = i * ((cells_x) * (cells_y + 1)) + (j * (cells_x)) + k;
                // float relative_to_center_face_x = (k * cell_side_x) - (WIDTH / 2);

                float x = ((float)k + 0.5f) * cell_side_x;
                float y = (float)j * cell_side_y;
                
                vy[idx] = stream_func_dx(x, y, 100.0f, 45.0f, 0.02, 20.0f, HEIGHT, WIDTH);

                // vy[idx] = U_ref * ((float)k + 0.5f) / (float)cells_x;
            }
        }
    }

    //---------------------------------------------------------------- w (vz):  cells_x * cells_y * (cells_z + 1)
    std::vector<float> vz(cells_y * cells_x * (cells_z + 1), 0.0);

    for (int i = 0; i < cells_x; i++)
    {
        for (int j = 0; j < cells_y; j++)
        {
            for (int k = 0; k < (cells_z + 1); k++)
            {
                int idx = k * (cells_x * cells_y) + j * cells_x + i;

                vz[idx] = 0.0f;
            }
        }
    }

    //---------------------------------------------------------------- upload into the existing velocity SSBOs (same size, so no re-allocation)
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, velocity.u);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, vx.size() * sizeof(float), vx.data());

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, velocity.v);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, vy.size() * sizeof(float), vy.data());

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, velocity.w);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, vz.size() * sizeof(float), vz.data());

    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
}
