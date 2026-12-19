#include "core/Codec.h"
#include "qt/ImageConv.h"
#include "qt/ImageIO.h"

#include <QImage>
#include <QStringList>

#include <chrono>
#include <iostream>
#include <string>

namespace {

bool parseRawSpec(const QString& spec, int& width, int& height, int& channels) {
    const QStringList parts = spec.split('x', Qt::KeepEmptyParts, Qt::CaseInsensitive);
    if (parts.size() != 3) {
        return false;
    }
    bool okW = false;
    bool okH = false;
    bool okC = false;
    width = parts[0].toInt(&okW);
    height = parts[1].toInt(&okH);
    channels = parts[2].toInt(&okC);
    return okW && okH && okC && width > 0 && height > 0 && (channels == 1 || channels == 3);
}

void printUsage() {
    std::cerr
        << "Usage: fic_cli <input_image> <output_image> [range_size=4] [domain_step=4] [decode_iters=10]\n"
        << "       fic_cli --raw <WxHxC> <input.raw> <output_image> [range_size=4] [domain_step=4] [decode_iters=10]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    int argIdx = 1;
    bool isRaw = false;
    int rawW = 0;
    int rawH = 0;
    int rawC = 0;

    if (argc >= 2 && std::string(argv[1]) == "--raw") {
        if (argc < 5 || !parseRawSpec(QString::fromLocal8Bit(argv[2]), rawW, rawH, rawC)) {
            printUsage();
            return 1;
        }
        isRaw = true;
        argIdx = 3;
    }

    if (argc < argIdx + 2) {
        printUsage();
        return 1;
    }

    const QString inputPath = QString::fromLocal8Bit(argv[argIdx]);
    const QString outputPath = QString::fromLocal8Bit(argv[argIdx + 1]);

    fic::CompressionParams params;
    int decodeIters = 10;
    try {
        if (argc >= argIdx + 3) params.rangeSize = std::stoi(argv[argIdx + 2]);
        if (argc >= argIdx + 4) params.domainStep = std::stoi(argv[argIdx + 3]);
        if (argc >= argIdx + 5) decodeIters = std::stoi(argv[argIdx + 4]);
    } catch (const std::exception& e) {
        std::cerr << "Invalid numeric argument: " << e.what() << "\n";
        return 1;
    }

    QImage inputImage;
    QString err;
    const bool loadedOk = isRaw
        ? fic::qt::loadRawImageFile(inputPath, rawW, rawH, rawC, inputImage, &err)
        : fic::qt::loadImageFile(inputPath, inputImage, &err);
    if (!loadedOk) {
        std::cerr << err.toStdString() << "\n";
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

    if (!fic::qt::saveImageFile(fic::qt::toQImage(decoded), outputPath, &err)) {
        std::cerr << err.toStdString() << "\n";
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
