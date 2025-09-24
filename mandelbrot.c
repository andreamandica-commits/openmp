#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define PGM_FILE "mandelbrot_output.pgm"

int main(int argc, char* argv[]) {
    if (argc != 9) {
        fprintf(stderr, "Usage: %s n_x n_y x_L y_L x_R y_R I_max\n", argv[0]);
        return EXIT_FAILURE;
    }

    // Parse command-line arguments
    int n_x = atoi(argv[1]);
    int n_y = atoi(argv[2]);
    double x_L = atof(argv[3]);
    double y_L = atof(argv[4]);
    double x_R = atof(argv[5]);
    double y_R = atof(argv[6]);
    int I_max = atoi(argv[7]);

    // Determine whether to use char (1 byte) or short int (2 bytes)
    int use_char = (I_max <= 255);

    // Compute step sizes
    double dx = (x_R - x_L) / n_x;
    double dy = (y_R - y_L) / n_y;

    // Allocate matrix
    void* M;
    if (use_char)
        M = malloc(n_y * n_x * sizeof(unsigned char));
    else
        M = malloc(n_y * n_x * sizeof(unsigned short));

    if (!M) {
        fprintf(stderr, "Memory allocation failed.\n");
        return EXIT_FAILURE;
    }

    // Compute Mandelbrot set
    #pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < n_y; j++) {
        for (int i = 0; i < n_x; i++) {
            double x0 = x_L + i * dx;
            double y0 = y_L + j * dy;
            double x = 0.0, y = 0.0;
            int iter = 0;

            while (x * x + y * y <= 4.0 && iter < I_max) {
                double xtemp = x * x - y * y + x0;
                y = 2.0 * x * y + y0;
                x = xtemp;
                iter++;
            }

            if (use_char)
                ((unsigned char*)M)[j * n_x + i] = (iter == I_max) ? 0 : iter;
            else
                ((unsigned short*)M)[j * n_x + i] = (iter == I_max) ? 0 : iter;
        }
    }

    // Output to PGM image
    FILE* fp = fopen(PGM_FILE, "wb");
    if (!fp) {
        perror("Cannot open output file");
        free(M);
        return EXIT_FAILURE;
    }

    fprintf(fp, "P5\n%d %d\n%d\n", n_x, n_y, (use_char ? 255 : 65535));

    if (use_char) {
        fwrite(M, sizeof(unsigned char), n_x * n_y, fp);
    } else {
        // Convert to big endian for PGM
        for (int i = 0; i < n_x * n_y; i++) {
            unsigned short val = ((unsigned short*)M)[i];
            fputc((val >> 8) & 0xFF, fp);
            fputc(val & 0xFF, fp);
        }
    }

    fclose(fp);
    free(M);

    printf("Mandelbrot image written to %s\n", PGM_FILE);
    return EXIT_SUCCESS;
}
