#include "core/Codec.h"

#include <QImage>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

namespace {

fic::GrayImage toGray(const QImage& img) {
    const QImage gray = img.convertToFormat(QImage::Format_Grayscale8);
    fic::GrayImage out;
    out.width = gray.width();
    out.height = gray.height();
    out.pixels.resize(static_cast<std::size_t>(out.width) * out.height);
    for (int y = 0; y < out.height; ++y) {
        const uchar* line = gray.constScanLine(y);
        for (int x = 0; x < out.width; ++x) {
            out.at(x, y) = static_cast<float>(line[x]);
        }
    }
    return out;
}

QImage toQImage(const fic::GrayImage& img) {
    QImage out(img.width, img.height, QImage::Format_Grayscale8);
    for (int y = 0; y < img.height; ++y) {
        uchar* line = out.scanLine(y);
        for (int x = 0; x < img.width; ++x) {
            line[x] = static_cast<uchar>(std::lround(std::clamp(img.at(x, y), 0.0f, 255.0f)));
        }
    }
    return out;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: fic_cli <input_image> <output_png> [range_size=4] [domain_step=4] [decode_iters=10]\n";
        return 1;
    }

    const QString inputPath = QString::fromLocal8Bit(argv[1]);
    const QString outputPath = QString::fromLocal8Bit(argv[2]);

    fic::CompressionParams params;
    if (argc >= 4) params.rangeSize = std::stoi(argv[3]);
    if (argc >= 5) params.domainStep = std::stoi(argv[4]);
    const int decodeIters = (argc >= 6) ? std::stoi(argv[5]) : 10;

    QImage inputImage(inputPath);
    if (inputImage.isNull()) {
        std::cerr << "Failed to load input image: " << argv[1] << "\n";
        return 1;
    }

    const fic::GrayImage src = toGray(inputImage);

    const auto t0 = std::chrono::steady_clock::now();
    const fic::CompressedImage compressed = fic::encode(src, params);
    const auto t1 = std::chrono::steady_clock::now();

    const auto t2 = std::chrono::steady_clock::now();
    const fic::GrayImage decoded = fic::decode(compressed, decodeIters);
    const auto t3 = std::chrono::steady_clock::now();

    const double psnr = fic::computePsnr(src, decoded);
    const auto encMs = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    const auto decMs = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();

    if (!toQImage(decoded).save(outputPath)) {
        std::cerr << "Failed to save output image: " << argv[2] << "\n";
        return 1;
    }

    std::cout << "Encoded " << compressed.width << "x" << compressed.height
              << " (" << compressed.transforms.size() << " blocks)"
              << " | encode=" << encMs << "ms"
              << " | decode=" << decMs << "ms"
              << " | PSNR=" << psnr << " dB\n";
    return 0;
}
