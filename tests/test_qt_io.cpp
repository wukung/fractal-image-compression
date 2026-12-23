#include "qt/ImageConv.h"
#include "qt/ImageIO.h"

#include <QColor>
#include <QFile>
#include <QImage>
#include <QImageWriter>
#include <QTemporaryDir>
#include <QtTest/QtTest>

#include <cstddef>
#include <cstring>
#include <fstream>
#include <cmath>
#include <limits>

namespace {

fic::Image makeSampleFicImage(int w, int h, int channels) {
    fic::Image img;
    img.channels.resize(channels);
    for (int c = 0; c < channels; ++c) {
        auto& plane = img.channels[c];
        plane.width = w;
        plane.height = h;
        plane.pixels.resize(static_cast<std::size_t>(w) * h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                plane.at(x, y) = static_cast<float>((x * (3 + c * 2) + y * (5 - c)) % 256);
            }
        }
    }
    return img;
}

QImage makeSampleRgbQImage(int w, int h) {
    QImage sample(w, h, QImage::Format_RGB888);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            sample.setPixelColor(x, y, QColor((x * 16) % 256, (y * 16) % 256, ((x + y) * 8) % 256));
        }
    }
    return sample;
}

} // namespace

class TestQtIo : public QObject {
    Q_OBJECT

private slots:
    void toQImageChannelCounts();
    void toByteEdgeCases();
    void imageFormatRoundTrip_data();
    void imageFormatRoundTrip();
    void defaultExtensionForFilter();
    void rawGrayscaleAndErrors();
    void rawRgb();
    void rawPaddedWidths_data();
    void rawPaddedWidths();
    void saveRejectsNullImage();
    void headerlessRawExtension();
};

void TestQtIo::toQImageChannelCounts() {
    QVERIFY(!fic::qt::toQImage(makeSampleFicImage(16, 16, 1)).isNull());
    QVERIFY(!fic::qt::toQImage(makeSampleFicImage(16, 16, 3)).isNull());
    QVERIFY(fic::qt::toQImage(fic::Image{}).isNull());
    QVERIFY(fic::qt::toQImage(makeSampleFicImage(16, 16, 2)).isNull());
    QVERIFY(fic::qt::toQImage(makeSampleFicImage(16, 16, 4)).isNull());
}

void TestQtIo::toByteEdgeCases() {
    QCOMPARE(fic::qt::toByte(std::numeric_limits<float>::quiet_NaN()), static_cast<uchar>(0));
    QCOMPARE(fic::qt::toByte(std::numeric_limits<float>::infinity()), static_cast<uchar>(0));
    QCOMPARE(fic::qt::toByte(-5.0f), static_cast<uchar>(0));
    QCOMPARE(fic::qt::toByte(300.0f), static_cast<uchar>(255));
    QCOMPARE(fic::qt::toByte(127.6f), static_cast<uchar>(128));
    // Must agree with std::lround everywhere, including just below and at halves.
    for (int i = 0; i < 255; ++i) {
        const float half = static_cast<float>(i) + 0.5f;
        for (const float v : {static_cast<float>(i), std::nextafter(half, 0.0f), half, std::nextafter(half, 256.0f)}) {
            QCOMPARE(fic::qt::toByte(v), static_cast<uchar>(std::lround(v)));
        }
    }
}

void TestQtIo::imageFormatRoundTrip_data() {
    QTest::addColumn<QString>("ext");
    QTest::addColumn<bool>("lossless");

    QTest::newRow("png") << "png" << true;
    QTest::newRow("jpg") << "jpg" << false;
    QTest::newRow("tif") << "tif" << false;
    QTest::newRow("bmp") << "bmp" << true;
}

void TestQtIo::imageFormatRoundTrip() {
    QFETCH(QString, ext);
    QFETCH(bool, lossless);
    // Some formats come from optional Qt plugins (e.g. TIFF from qtimageformats).
    if (!QImageWriter::supportedImageFormats().contains(ext.toLatin1())) {
        QSKIP("Qt image format plugin is not installed");
    }

    QTemporaryDir tempDir;
    QVERIFY(tempDir.isValid());

    const QImage sample = makeSampleRgbQImage(16, 16);
    const QString path = tempDir.filePath(QString("roundtrip.%1").arg(ext));
    QString err;

    QVERIFY2(fic::qt::saveImageFile(sample, path, &err), qPrintable(err));
    QImage loaded;
    QVERIFY2(fic::qt::loadImageFile(path, loaded, &err), qPrintable(err));
    QCOMPARE(loaded.width(), 16);
    QCOMPARE(loaded.height(), 16);

    if (lossless) {
        const QImage loadedRgb = loaded.convertToFormat(QImage::Format_RGB888);
        for (int y = 0; y < 16; ++y) {
            QCOMPARE(std::memcmp(loadedRgb.constScanLine(y), sample.constScanLine(y), 16 * 3), 0);
        }
    }
}

void TestQtIo::defaultExtensionForFilter() {
    QCOMPARE(fic::qt::defaultExtensionForFilter("JPEG (*.jpg *.jpeg)"), QString("jpg"));
    QCOMPARE(fic::qt::defaultExtensionForFilter("PNG (*.png)"), QString("png"));
    QCOMPARE(fic::qt::defaultExtensionForFilter("All Files (*)"), QString(""));
}

void TestQtIo::rawGrayscaleAndErrors() {
    QTemporaryDir tempDir;
    QVERIFY(tempDir.isValid());

    const QString rawPath = tempDir.filePath("gray_16x16.raw");
    {
        std::ofstream out(rawPath.toStdString(), std::ios::binary);
        for (int i = 0; i < 16 * 16; ++i) {
            const char v = static_cast<char>(i & 0xFF);
            out.write(&v, 1);
        }
    }

    QString err;
    QImage rawGray;
    QVERIFY2(fic::qt::loadRawImageFile(rawPath, 16, 16, 1, rawGray, &err), qPrintable(err));
    QCOMPARE(rawGray.format(), QImage::Format_Grayscale8);
    QCOMPARE(rawGray.width(), 16);
    QCOMPARE(rawGray.height(), 16);

    for (int y = 0; y < 16; ++y) {
        const uchar* line = rawGray.constScanLine(y);
        for (int x = 0; x < 16; ++x) {
            QCOMPARE(line[x], static_cast<uchar>((y * 16 + x) & 0xFF));
        }
    }

    QVERIFY(!fic::qt::loadRawImageFile(rawPath, 16, 16, 3, rawGray, &err));
    QVERIFY(!fic::qt::loadRawImageFile(rawPath, 8, 8, 1, rawGray, &err));
    QVERIFY(!fic::qt::loadRawImageFile(rawPath, 16, 16, 2, rawGray, &err));
    QVERIFY(!fic::qt::loadRawImageFile(rawPath, 0, 16, 1, rawGray, &err));
    QVERIFY(!fic::qt::loadRawImageFile(rawPath, -4, 16, 1, rawGray, &err));
    QVERIFY(!fic::qt::loadRawImageFile(tempDir.filePath("nonexistent.raw"), 16, 16, 1, rawGray, &err));
}

void TestQtIo::rawRgb() {
    QTemporaryDir tempDir;
    QVERIFY(tempDir.isValid());

    const QString rawPath = tempDir.filePath("rgb_8x8.raw");
    {
        std::ofstream out(rawPath.toStdString(), std::ios::binary);
        for (int i = 0; i < 8 * 8 * 3; ++i) {
            const char v = static_cast<char>(i & 0xFF);
            out.write(&v, 1);
        }
    }

    QString err;
    QImage rawRgb;
    QVERIFY2(fic::qt::loadRawImageFile(rawPath, 8, 8, 3, rawRgb, &err), qPrintable(err));
    QCOMPARE(rawRgb.format(), QImage::Format_RGB888);
    QCOMPARE(rawRgb.width(), 8);
    QCOMPARE(rawRgb.height(), 8);

    for (int y = 0; y < 8; ++y) {
        const uchar* line = rawRgb.constScanLine(y);
        for (int x = 0; x < 8 * 3; ++x) {
            QCOMPARE(line[x], static_cast<uchar>((y * 8 * 3 + x) & 0xFF));
        }
    }
}

void TestQtIo::rawPaddedWidths_data() {
    QTest::addColumn<int>("width");
    QTest::addColumn<int>("height");
    QTest::addColumn<int>("channels");
    QTest::addColumn<QString>("filename");

    QTest::newRow("gray-5x4") << 5 << 4 << 1 << "pad_gray_5x4.raw";
    QTest::newRow("rgb-5x4")  << 5 << 4 << 3 << "pad_rgb_5x4.raw";
}

void TestQtIo::rawPaddedWidths() {
    QFETCH(int, width);
    QFETCH(int, height);
    QFETCH(int, channels);
    QFETCH(QString, filename);

    QTemporaryDir tempDir;
    QVERIFY(tempDir.isValid());

    const QString path = tempDir.filePath(filename);
    {
        std::ofstream out(path.toStdString(), std::ios::binary);
        for (int i = 0; i < width * height * channels; ++i) {
            const char v = static_cast<char>((i * 7 + 13) & 0xFF);
            out.write(&v, 1);
        }
    }

    QString err;
    QImage img;
    QVERIFY2(fic::qt::loadRawImageFile(path, width, height, channels, img, &err), qPrintable(err));
    QCOMPARE(img.format(), channels == 1 ? QImage::Format_Grayscale8 : QImage::Format_RGB888);
    QCOMPARE(img.width(), width);
    QCOMPARE(img.height(), height);

    for (int y = 0; y < height; ++y) {
        const uchar* line = img.constScanLine(y);
        for (int x = 0; x < width * channels; ++x) {
            const uchar expected = static_cast<uchar>(((y * width * channels + x) * 7 + 13) & 0xFF);
            QCOMPARE(line[x], expected);
        }
    }
}

void TestQtIo::saveRejectsNullImage() {
    QTemporaryDir tempDir;
    QVERIFY(tempDir.isValid());

    const QString outPath = tempDir.filePath("should_not_exist.png");
    QString err;
    QVERIFY(!fic::qt::saveImageFile(QImage(), outPath, &err));
    QVERIFY(!QFile::exists(outPath));
}

void TestQtIo::headerlessRawExtension() {
    QVERIFY(fic::qt::isHeaderlessRawExtension("frame.RAW"));
    QVERIFY(fic::qt::isHeaderlessRawExtension("frame.bin"));
    QVERIFY(!fic::qt::isHeaderlessRawExtension("photo.png"));
}

QTEST_GUILESS_MAIN(TestQtIo)
#include "test_qt_io.moc"
