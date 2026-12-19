#include "core/Codec.h"
#include "qt/ImageConv.h"

#include <QImage>

#include <chrono>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: fic_cli <input_image> <output_png> [range_size=4] [domain_step=4] [decode_iters=10]\n";
        return 1;
    }

    const QString inputPath = QString::fromLocal8Bit(argv[1]);
    const QString outputPath = QString::fromLocal8Bit(argv[2]);

    fic::CompressionParams params;
    int decodeIters = 10;
    try {
        if (argc >= 4) params.rangeSize = std::stoi(argv[3]);
        if (argc >= 5) params.domainStep = std::stoi(argv[4]);
        if (argc >= 6) decodeIters = std::stoi(argv[5]);
    } catch (const std::exception& e) {
        std::cerr << "Invalid numeric argument: " << e.what() << "\n";
        return 1;
    }

    QImage inputImage(inputPath);
    if (inputImage.isNull()) {
        std::cerr << "Failed to load input image: " << argv[1] << "\n";
        return 1;
    }

    const auto mode = inputImage.isGrayscale() ? fic::qt::ColorMode::Grayscale : fic::qt::ColorMode::Rgb;
    const fic::Image src = fic::qt::toImage(inputImage, mode);

    const auto t0 = std::chrono::steady_clock::now();
    const fic::CompressedImage compressed = fic::encode(src, params);
    const auto t1 = std::chrono::steady_clock::now();
    if (compressed.empty()) {
        std::cerr << "Encoding failed (invalid image dimensions or parameters).\n";
        return 1;
    }

    const auto t2 = std::chrono::steady_clock::now();
    const fic::Image decoded = fic::decode(compressed, decodeIters);
    const auto t3 = std::chrono::steady_clock::now();
    if (decoded.empty()) {
        std::cerr << "Decoding failed.\n";
        return 1;
    }

    const double psnr = fic::computePsnr(src, decoded);
    const auto encMs = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    const auto decMs = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();

    if (!fic::qt::toQImage(decoded).save(outputPath)) {
        std::cerr << "Failed to save output image: " << argv[2] << "\n";
        return 1;
    }

    std::cout << "Encoded " << compressed.width << "x" << compressed.height
              << " (" << (compressed.channelCount() == 1 ? "Gray" : "RGB")
              << ", " << compressed.totalBlocks() << " blocks)"
              << " | encode=" << encMs << "ms"
              << " | decode=" << decMs << "ms"
              << " | PSNR=" << psnr << " dB\n";
    return 0;
}
