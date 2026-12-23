#include "core/Codec.h"
#include "core/ComputeBackend.h"
#include "core/DomainSearch.h"
#include "qt/ImageConv.h"
#include "qt/ImageIO.h"

#include <QImage>
#include <QStringList>

#include <cctype>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace {

bool parseStrictPositiveInt(const char* text, int& out) {
    if (!text || text[0] == '\0') {
        return false;
    }
    for (const char* p = text; *p != '\0'; ++p) {
        if (!std::isdigit(static_cast<unsigned char>(*p))) {
            return false;
        }
    }
    char* end = nullptr;
    const unsigned long val = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0' || val == 0 || val > static_cast<unsigned long>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

bool parseRawSpec(const QString& spec, int& width, int& height, int& channels) {
    const QStringList parts = spec.split('x', Qt::KeepEmptyParts, Qt::CaseInsensitive);
    if (parts.size() != 3) {
        return false;
    }
    const QByteArray wBytes = parts[0].toLatin1();
    const QByteArray hBytes = parts[1].toLatin1();
    const QByteArray cBytes = parts[2].toLatin1();
    return parseStrictPositiveInt(wBytes.constData(), width)
        && parseStrictPositiveInt(hBytes.constData(), height)
        && parseStrictPositiveInt(cBytes.constData(), channels)
        && (channels == 1 || channels == 3);
}

void printUsage() {
    const std::string search = fic::searchStrategyKeyList("|");
    std::cerr
        << "Usage: fic_cli --hwinfo\n"
        << "       fic_cli [--ycbcr] [--fast] [--backend <auto|cpu|metal|apple|nvidia|intel>] [--search <" << search << ">] <input_image> <output_image> [range_size=4] [domain_step=4] [decode_iters=10]\n"
        << "       fic_cli [--ycbcr] [--fast] [--backend <auto|cpu|metal|apple|nvidia|intel>] [--search <" << search << ">] --raw <WxHxC> <input.raw> <output_image> [range_size=4] [domain_step=4] [decode_iters=10]\n";
}

void printHardwareInfo() {
    const fic::HardwareInfo& hw = fic::detectHardware();
    std::cout << "Hardware: " << hw.summary << "\n";
    std::cout << "Available backends:\n";
    for (fic::ComputeBackend b : hw.availableBackends) {
        std::cout << "  - " << fic::backendShortKey(b)
                  << " (" << fic::backendName(b) << ")"
                  << (b == hw.preferredBackend ? " [preferred]" : "")
                  << "\n";
    }
    std::cout << "Available search strategies:\n";
    for (fic::SearchStrategy s : fic::availableSearchStrategies()) {
        std::cout << "  - " << fic::searchStrategyShortKey(s)
                  << " (" << fic::searchStrategyName(s) << ")\n";
    }
}

} // namespace

int main(int argc, char* argv[]) {
    int argIdx = 1;
    bool useYCbCr = false;
    bool isRaw = false;
    int rawW = 0;
    int rawH = 0;
    int rawC = 0;
    fic::ComputeBackend requestedBackend = fic::ComputeBackend::Auto;
    fic::SearchStrategy requestedSearch = fic::SearchStrategy::Exhaustive;

    while (argIdx < argc) {
        const std::string arg = argv[argIdx];
        if (arg == "--hwinfo") {
            printHardwareInfo();
            return 0;
        } else if (arg == "--ycbcr") {
            useYCbCr = true;
            ++argIdx;
        } else if (arg == "--fast") {
            requestedSearch = fic::SearchStrategy::QuadrantClass; // Shorthand for --search fast
            ++argIdx;
        } else if (arg == "--backend") {
            if (argIdx + 1 >= argc || !fic::parseBackendKey(argv[argIdx + 1], requestedBackend)) {
                std::cerr << "Invalid backend name (expected auto, cpu, metal, apple, nvidia, or intel).\n";
                printUsage();
                return 1;
            }
            argIdx += 2;
        } else if (arg == "--search") {
            if (argIdx + 1 >= argc || !fic::parseSearchStrategyKey(argv[argIdx + 1], requestedSearch)) {
                std::cerr << "Invalid search strategy (expected one of: " << fic::searchStrategyKeyList(", ") << ").\n";
                printUsage();
                return 1;
            }
            argIdx += 2;
        } else if (arg == "--raw") {
            if (argIdx + 1 >= argc || !parseRawSpec(QString::fromLocal8Bit(argv[argIdx + 1]), rawW, rawH, rawC)) {
                printUsage();
                return 1;
            }
            isRaw = true;
            argIdx += 2;
        } else {
            break;
        }
    }

    if (argc < argIdx + 2) {
        printUsage();
        return 1;
    }

    const QString inputPath = QString::fromLocal8Bit(argv[argIdx]);
    const QString outputPath = QString::fromLocal8Bit(argv[argIdx + 1]);

    fic::CompressionParams params;
    params.backend = requestedBackend;
    params.searchStrategy = requestedSearch;
    if (!fic::searchStrategySupportsAcceleratedBackend(requestedSearch)
        && requestedBackend != fic::ComputeBackend::Auto
        && requestedBackend != fic::ComputeBackend::Cpu) {
        std::cerr << "Warning: search strategy '" << fic::searchStrategyShortKey(requestedSearch)
                  << "' runs on CPU; overriding requested backend '"
                  << fic::backendName(requestedBackend) << "'.\n";
    } else if (requestedBackend != fic::ComputeBackend::Auto && !fic::isBackendAvailable(requestedBackend)) {
        std::cerr << "Warning: backend '" << fic::backendName(requestedBackend)
                  << "' is not available on this machine; falling back to "
                  << fic::backendName(fic::resolveBackend(requestedBackend)) << ".\n";
    }
    int decodeIters = 10;
    if ((argc >= argIdx + 3 && !parseStrictPositiveInt(argv[argIdx + 2], params.rangeSize))
        || (argc >= argIdx + 4 && !parseStrictPositiveInt(argv[argIdx + 3], params.domainStep))
        || (argc >= argIdx + 5 && !parseStrictPositiveInt(argv[argIdx + 4], decodeIters))) {
        std::cerr << "Invalid numeric argument (expected positive integer).\n";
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
    if (useYCbCr && src.channelCount() == 3) {
        params.colorSpace = fic::ColorSpace::YCbCr420;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::string encodeErr;
    const fic::CompressedImage compressed = fic::encode(src, params, nullptr, nullptr, &encodeErr);
    const auto t1 = std::chrono::steady_clock::now();
    if (compressed.empty()) {
        std::cerr << "Encoding failed: "
                  << (encodeErr.empty() ? "invalid image dimensions or parameters." : encodeErr) << "\n";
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

    const char* csName = "Gray";
    if (compressed.colorSpace == fic::ColorSpace::Rgb) csName = "RGB";
    else if (compressed.colorSpace == fic::ColorSpace::YCbCr420) csName = "YCbCr420";

    const std::size_t ficBytes = fic::serializedSizeBytes(compressed);
    const double totalPixels = static_cast<double>(compressed.width) * static_cast<double>(compressed.height);
    const double bpp = (totalPixels > 0.0) ? (static_cast<double>(ficBytes) * 8.0 / totalPixels) : 0.0;
    const double rawBytes = totalPixels * (compressed.colorSpace == fic::ColorSpace::Grayscale ? 1.0 : 3.0);
    const double ratio = (ficBytes > 0) ? (rawBytes / static_cast<double>(ficBytes)) : 0.0;

    std::cout << "Encoded " << compressed.width << "x" << compressed.height
              << " (" << csName
              << ", " << compressed.totalBlocks() << " blocks)"
              << " | backend=" << fic::backendName(compressed.backendUsed)
              << " | search=" << fic::searchStrategyShortKey(compressed.searchStrategyUsed)
              << " | bitrate=" << bpp << " bpp"
              << " | ratio=" << ratio << ":1"
              << " | encode=" << encMs << "ms"
              << " | decode=" << decMs << "ms"
              << " | PSNR=" << psnr << " dB\n";
    return 0;
}
