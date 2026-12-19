#pragma once

#include <QByteArray>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QImageReader>
#include <QImageWriter>
#include <QSet>
#include <QString>
#include <QStringList>

#include <cstdint>
#include <limits>
#include <utility>

namespace fic::qt {

inline bool isHeaderlessRawExtension(const QString& path) {
    const QString ext = QFileInfo(path).suffix().toLower();
    return ext == "raw" || ext == "bin";
}

// Loads any image format supported by the installed Qt6 QImageReader plugins
// (PNG, JPEG, TIFF, BMP, WebP, GIF, PNM, AVIF, HEIF, camera RAW via kimg_raw, etc.).
inline bool loadImageFile(const QString& path, QImage& out, QString* errorOut = nullptr) {
    QImageReader reader(path);
    reader.setAutoTransform(true);
    const QImage image = reader.read();
    if (image.isNull()) {
        if (errorOut) {
            *errorOut = reader.errorString().isEmpty()
                ? QStringLiteral("Failed to load image: ") + path
                : reader.errorString();
        }
        return false;
    }
    out = image;
    return true;
}

// Loads headerless 8-bit raw pixel data (1 = Grayscale, 3 = interleaved RGB)
// by streaming directly into QImage scanlines to avoid doubling peak memory.
inline bool loadRawImageFile(
    const QString& path,
    int width,
    int height,
    int channels,
    QImage& out,
    QString* errorOut = nullptr) {

    if (width <= 0 || height <= 0 || (channels != 1 && channels != 3)) {
        if (errorOut) {
            *errorOut = QStringLiteral("Invalid raw dimensions or channel count (expected 1 or 3).");
        }
        return false;
    }

    const std::uint64_t w = static_cast<std::uint64_t>(width);
    const std::uint64_t h = static_cast<std::uint64_t>(height);
    const std::uint64_t c = static_cast<std::uint64_t>(channels);
    if (w > std::numeric_limits<std::uint64_t>::max() / h
        || w * h > std::numeric_limits<std::uint64_t>::max() / c) {
        if (errorOut) {
            *errorOut = QStringLiteral("Raw image size overflows 64-bit integer.");
        }
        return false;
    }
    const std::uint64_t expectedBytes = w * h * c;

    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        if (errorOut) {
            *errorOut = QStringLiteral("Failed to open raw file: ") + path;
        }
        return false;
    }

    const qint64 fileSize = file.size();
    if (fileSize < 0) {
        if (errorOut) {
            *errorOut = QStringLiteral("Failed to determine raw file size: ") + path;
        }
        return false;
    }
    if (static_cast<std::uint64_t>(fileSize) != expectedBytes) {
        if (errorOut) {
            *errorOut = QString("Raw file size mismatch: got %1 bytes, expected %2 bytes (%3x%4x%5).")
                            .arg(fileSize)
                            .arg(expectedBytes)
                            .arg(width)
                            .arg(height)
                            .arg(channels);
        }
        return false;
    }

    const QImage::Format fmt = (channels == 1) ? QImage::Format_Grayscale8 : QImage::Format_RGB888;
    QImage image(width, height, fmt);
    if (image.isNull()) {
        if (errorOut) {
            *errorOut = QStringLiteral("Failed to allocate image buffer for raw file.");
        }
        return false;
    }

    const std::size_t rowBytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
    if (rowBytes > static_cast<std::size_t>(std::numeric_limits<qint64>::max())
        || static_cast<std::size_t>(image.bytesPerLine()) < rowBytes) {
        if (errorOut) {
            *errorOut = QStringLiteral("Raw image row size exceeds supported buffer stride.");
        }
        return false;
    }

    const qint64 rowBytesSigned = static_cast<qint64>(rowBytes);
    for (int y = 0; y < height; ++y) {
        const qint64 got = file.read(reinterpret_cast<char*>(image.scanLine(y)), rowBytesSigned);
        if (got != rowBytesSigned) {
            if (errorOut) {
                *errorOut = QStringLiteral("Failed to read complete raw file data.");
            }
            return false;
        }
    }

    out = std::move(image);
    return true;
}

// Saves an image using Qt6 QImageWriter (format inferred from file extension).
inline bool saveImageFile(const QImage& image, const QString& path, QString* errorOut = nullptr) {
    if (image.isNull()) {
        if (errorOut) {
            *errorOut = QStringLiteral("Cannot save an empty image.");
        }
        return false;
    }

    QImageWriter writer(path);
    if (!writer.write(image)) {
        if (errorOut) {
            *errorOut = writer.errorString().isEmpty()
                ? QStringLiteral("Failed to save image: ") + path
                : writer.errorString();
        }
        return false;
    }
    return true;
}

inline QStringList supportedPatternList(const QList<QByteArray>& formats) {
    QSet<QString> unique;
    QStringList patterns;
    for (const QByteArray& rawFmt : formats) {
        const QString ext = QString::fromLatin1(rawFmt).toLower();
        if (ext.isEmpty() || unique.contains(ext)) {
            continue;
        }
        unique.insert(ext);
        patterns.append("*." + ext);
    }
    return patterns;
}

inline QString buildOpenFileFilter() {
    QStringList patterns = supportedPatternList(QImageReader::supportedImageFormats());
    const QStringList extra = {
        "*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp", "*.webp", "*.pgm", "*.ppm", "*.raw", "*.bin"
    };
    for (const QString& pat : extra) {
        if (!patterns.contains(pat)) {
            patterns.append(pat);
        }
    }
    patterns.sort();

    return QString(
        "All Supported Images (%1);;"
        "PNG (*.png);;"
        "JPEG (*.jpg *.jpeg);;"
        "TIFF (*.tif *.tiff);;"
        "BMP / GIF / WebP (*.bmp *.gif *.webp);;"
        "Netpbm (*.pbm *.pgm *.ppm);;"
        "Camera RAW (*.dng *.cr2 *.cr3 *.nef *.arw *.orf *.rw2 *.raf *.pef);;"
        "Raw Pixel Data (*.raw *.bin);;"
        "All Files (*)")
        .arg(patterns.join(' '));
}

inline QString buildSaveFileFilter() {
    QSet<QString> writable;
    for (const QByteArray& rawFmt : QImageWriter::supportedImageFormats()) {
        writable.insert(QString::fromLatin1(rawFmt).toLower());
    }

    QStringList filters;
    if (writable.contains("png")) filters.append("PNG (*.png)");
    if (writable.contains("jpg") || writable.contains("jpeg")) filters.append("JPEG (*.jpg *.jpeg)");
    if (writable.contains("tif") || writable.contains("tiff")) filters.append("TIFF (*.tif *.tiff)");
    if (writable.contains("webp")) filters.append("WebP (*.webp)");
    if (writable.contains("bmp")) filters.append("BMP (*.bmp)");
    if (writable.contains("ppm")) filters.append("PPM (*.ppm)");
    if (writable.contains("pgm")) filters.append("PGM (*.pgm)");
    filters.append("All Files (*)");
    return filters.join(";;");
}

} // namespace fic::qt
