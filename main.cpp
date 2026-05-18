#include <iostream>
#include <fstream>
#include <filesystem>
#include <string>
#include <omp.h>
#include <opencv2/opencv.hpp>

const int THREADS = 2;
const int ITERATIONS = 20;

// ==========================================
// Sequential grayscale conversion
// ==========================================
double processSequential(const std::string& imagePath)
{
    cv::Mat image = cv::imread(imagePath);

    if (image.empty()) {
        std::cout << "Failed to load: " << imagePath << std::endl;
        return -1;
    }

    double start = omp_get_wtime();

    for (int y = 0; y < image.rows; y++) {

        for (int x = 0; x < image.cols; x++) {

            cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);

            uchar gray = static_cast<uchar>(
                (pixel[0] + pixel[1] + pixel[2]) / 3
            );

            image.at<cv::Vec3b>(y, x) =
                cv::Vec3b(gray, gray, gray);
        }
    }

    double end = omp_get_wtime();

    return end - start;
}

// ==========================================
// Parallel grayscale conversion using OpenMP
// ==========================================
double processParallel(const std::string& imagePath)
{
    cv::Mat image = cv::imread(imagePath);

    if (image.empty()) {
        std::cout << "Failed to load: " << imagePath << std::endl;
        return -1;
    }

    omp_set_num_threads(THREADS);

    double start = omp_get_wtime();

    #pragma omp parallel for
    for (int y = 0; y < image.rows; y++) {

        cv::Vec3b* row = image.ptr<cv::Vec3b>(y);

        for (int x = 0; x < image.cols; x++) {

            cv::Vec3b pixel = row[x];

            uchar gray = static_cast<uchar>(
                (pixel[0] + pixel[1] + pixel[2]) / 3
            );

            row[x] = cv::Vec3b(gray, gray, gray);
        }
    }

    double end = omp_get_wtime();

    return end - start;
}

int main()
{
    std::cout << "===== OPENMP IMAGE PROCESSING TEST =====\n\n";

    // Create results folder if missing
    std::filesystem::create_directories("results");

    // Open CSV file
    std::ofstream file("results/timings.csv");

    if (!file.is_open()) {
        std::cout << "Failed to create timings.csv\n";
        return -1;
    }

    // CSV HEADER
    file << "Image,Threads,Iterations,Sequential,Parallel,Speedup\n";

    // Image paths
    std::string imagePaths[] = {
        "images/small.jpg",
        "images/medium.jpg",
        "images/large.jpg"
    };

    // Image labels
    std::string imageNames[] = {
        "small",
        "medium",
        "large"
    };

    // Process all images
    for (int i = 0; i < 3; i++) {

        std::cout << "Processing: "
                  << imagePaths[i]
                  << std::endl;

        double sequentialTime = 0;
        double parallelTime = 0;

        // Run multiple iterations (for averaging)
        for (int j = 0; j < ITERATIONS; j++) {

            sequentialTime += processSequential(imagePaths[i]);

            parallelTime += processParallel(imagePaths[i]);
        }

        // Average times
        sequentialTime /= ITERATIONS;
        parallelTime /= ITERATIONS;

        // Calculate speedup
        double speedup = sequentialTime / parallelTime;

        // Save to CSV
        file << imageNames[i] << ","
             << THREADS << ","
             << ITERATIONS << ","
             << sequentialTime << ","
             << parallelTime << ","
             << speedup << "\n";

        // Print results
        std::cout << "Sequential Time: "
                  << sequentialTime
                  << " seconds\n";

        std::cout << "Parallel Time: "
                  << parallelTime
                  << " seconds\n";

        std::cout << "Speedup: "
                  << speedup
                  << "\n\n";
    }

    file.close();

    std::cout << "CSV file generated successfully!\n";
    std::cout << "Saved to: results/timings.csv\n";

    return 0;
}