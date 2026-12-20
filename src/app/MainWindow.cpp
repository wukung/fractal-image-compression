#include "app/MainWindow.h"
#include "core/Codec.h"
#include "qt/ImageIO.h"

#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QMetaObject>
#include <QPixmap>
#include <QProgressBar>
#include <QPushButton>
#include <QResizeEvent>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <chrono>
#include <cmath>

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent) {
    buildUi();
    setWindowTitle("Fractal Image Compression (Qt6)");
    resize(1100, 700);
}

MainWindow::~MainWindow() {
    m_cancelRequested.store(true);
    joinWorker();
}

void MainWindow::buildUi() {
    auto* central = new QWidget(this);
    auto* rootLayout = new QVBoxLayout(central);

    // Top control bar
    auto* controlsBox = new QGroupBox("Compression Settings", central);
    auto* controlsLayout = new QHBoxLayout(controlsBox);

    m_openBtn = new QPushButton("Open Image", controlsBox);
    m_openFicBtn = new QPushButton("Open .fic", controlsBox);

    m_colorModeCombo = new QComboBox(controlsBox);
    m_colorModeCombo->addItem("RGB", static_cast<int>(fic::ColorSpace::Rgb));
    m_colorModeCombo->addItem("YCbCr 4:2:0", static_cast<int>(fic::ColorSpace::YCbCr420));
    m_colorModeCombo->addItem("Grayscale", static_cast<int>(fic::ColorSpace::Grayscale));
    m_colorModeCombo->setEnabled(false);

    m_rangeSizeCombo = new QComboBox(controlsBox);
    m_rangeSizeCombo->addItem("4 x 4", 4);
    m_rangeSizeCombo->addItem("8 x 8", 8);

    m_domainStepSpin = new QSpinBox(controlsBox);
    m_domainStepSpin->setRange(1, 16);
    m_domainStepSpin->setValue(4);

    m_iterationsSpin = new QSpinBox(controlsBox);
    m_iterationsSpin->setRange(1, 20);
    m_iterationsSpin->setValue(10);

    m_encodeBtn = new QPushButton("Compress && Decode", controlsBox);
    m_encodeBtn->setEnabled(false);

    m_cancelBtn = new QPushButton("Cancel", controlsBox);
    m_cancelBtn->setEnabled(false);

    m_saveFicBtn = new QPushButton("Save .fic", controlsBox);
    m_saveFicBtn->setEnabled(false);

    m_saveImgBtn = new QPushButton("Save Image", controlsBox);
    m_saveImgBtn->setEnabled(false);

    controlsLayout->addWidget(m_openBtn);
    controlsLayout->addWidget(m_openFicBtn);
    controlsLayout->addSpacing(12);
    controlsLayout->addWidget(new QLabel("Mode:", controlsBox));
    controlsLayout->addWidget(m_colorModeCombo);
    controlsLayout->addWidget(new QLabel("Range:", controlsBox));
    controlsLayout->addWidget(m_rangeSizeCombo);
    controlsLayout->addWidget(new QLabel("Domain Step:", controlsBox));
    controlsLayout->addWidget(m_domainStepSpin);
    controlsLayout->addWidget(new QLabel("Decode Iters:", controlsBox));
    controlsLayout->addWidget(m_iterationsSpin);
    controlsLayout->addSpacing(12);
    controlsLayout->addWidget(m_encodeBtn);
    controlsLayout->addWidget(m_cancelBtn);
    controlsLayout->addStretch();
    controlsLayout->addWidget(m_saveFicBtn);
    controlsLayout->addWidget(m_saveImgBtn);

    // Side-by-side image preview splitter
    auto* splitter = new QSplitter(Qt::Horizontal, central);

    auto makeImagePane = [&](const QString& title, QLabel*& targetLabel) {
        auto* box = new QGroupBox(title, splitter);
        auto* layout = new QVBoxLayout(box);
        targetLabel = new QLabel("No image loaded", box);
        targetLabel->setAlignment(Qt::AlignCenter);
        targetLabel->setMinimumSize(320, 320);
        targetLabel->setStyleSheet("QLabel { background: #1e293b; color: #94a3b8; border-radius: 6px; }");
        layout->addWidget(targetLabel);
        return box;
    };

    splitter->addWidget(makeImagePane("Original", m_originalLabel));
    splitter->addWidget(makeImagePane("Reconstructed", m_reconstructedLabel));

    // Bottom progress and metrics row
    auto* bottomLayout = new QHBoxLayout();
    m_progressBar = new QProgressBar(central);
    m_progressBar->setRange(0, 100);
    m_progressBar->setValue(0);
    m_progressBar->setFixedWidth(240);

    m_metricsLabel = new QLabel("Ready. Load an image to begin.", central);
    bottomLayout->addWidget(m_progressBar);
    bottomLayout->addSpacing(12);
    bottomLayout->addWidget(m_metricsLabel, 1);

    rootLayout->addWidget(controlsBox);
    rootLayout->addWidget(splitter, 1);
    rootLayout->addLayout(bottomLayout);

    setCentralWidget(central);
    statusBar()->showMessage("Ready");

    connect(m_openBtn, &QPushButton::clicked, this, &MainWindow::onOpenImage);
    connect(m_encodeBtn, &QPushButton::clicked, this, &MainWindow::onEncodeClicked);
    connect(m_cancelBtn, &QPushButton::clicked, this, &MainWindow::onCancelClicked);
    connect(m_saveFicBtn, &QPushButton::clicked, this, &MainWindow::onSaveFic);
    connect(m_openFicBtn, &QPushButton::clicked, this, &MainWindow::onOpenFic);
    connect(m_saveImgBtn, &QPushButton::clicked, this, &MainWindow::onSaveReconstructed);
    connect(m_iterationsSpin, &QSpinBox::valueChanged, this, &MainWindow::onRedecodeChanged);
    connect(m_colorModeCombo, &QComboBox::currentIndexChanged, this, &MainWindow::onColorModeChanged);
}

void MainWindow::resizeEvent(QResizeEvent* event) {
    QMainWindow::resizeEvent(event);
    updatePreviewLabels();
}

void MainWindow::onOpenImage() {
    const QString path = QFileDialog::getOpenFileName(
        this,
        "Open Image",
        QString(),
        fic::qt::buildOpenFileFilter());
    if (path.isEmpty()) {
        return;
    }

    QImage loaded;
    QString err;
    const QString ext = QFileInfo(path).suffix().toLower();
    // Try QImageReader first for .raw so camera RAW files handled by kimg_raw still open directly.
    bool openedByReader = false;
    if (ext == "raw") {
        openedByReader = fic::qt::loadImageFile(path, loaded, &err);
    }

    if (!openedByReader && fic::qt::isHeaderlessRawExtension(path)) {
        if (!promptHeaderlessRawDialog(path, loaded, &err)) {
            if (!err.isEmpty()) {
                QMessageBox::warning(this, "Error", err);
            }
            return;
        }
    } else if (!openedByReader && !fic::qt::loadImageFile(path, loaded, &err)) {
        QMessageBox::warning(this, "Error", err);
        return;
    }

    m_sourceKind = SourceKind::Image;
    m_loadedImage = loaded;
    setColorModeCombo(loaded.isGrayscale() ? fic::ColorSpace::Grayscale : fic::ColorSpace::YCbCr420);
    updateSourceFromLoadedImage();
    statusBar()->showMessage(path);
}

bool MainWindow::promptHeaderlessRawDialog(const QString& path, QImage& out, QString* errorOut) {
    const qint64 fileSize = QFileInfo(path).size();
    if (fileSize <= 0) {
        if (errorOut) *errorOut = "Raw file is empty or unreadable:\n" + path;
        return false;
    }

    constexpr qint64 kMaxDim = 65535;
    int guessW = 512;
    int guessH = 512;
    int guessChannels = 1;

    auto tryGuessSquare = [&](qint64 bytes, int ch) -> bool {
        if (bytes <= 0 || (bytes % ch) != 0) {
            return false;
        }
        const qint64 pixels = bytes / ch;
        if (pixels > kMaxDim * kMaxDim) {
            return false;
        }
        const qint64 side = static_cast<qint64>(std::llround(std::sqrt(static_cast<double>(pixels))));
        if (side >= 1 && side <= kMaxDim && side * side == pixels) {
            guessW = static_cast<int>(side);
            guessH = static_cast<int>(side);
            guessChannels = ch;
            return true;
        }
        return false;
    };
    if (!tryGuessSquare(fileSize, 1)) {
        tryGuessSquare(fileSize, 3);
    }

    QDialog dialog(this);
    dialog.setWindowTitle("Open Raw Pixel Data");
    auto* form = new QFormLayout(&dialog);

    auto* widthSpin = new QSpinBox(&dialog);
    widthSpin->setRange(1, static_cast<int>(kMaxDim));
    widthSpin->setValue(guessW);

    auto* heightSpin = new QSpinBox(&dialog);
    heightSpin->setRange(1, static_cast<int>(kMaxDim));
    heightSpin->setValue(guessH);

    auto* channelCombo = new QComboBox(&dialog);
    channelCombo->addItem("Grayscale (8-bit)", 1);
    channelCombo->addItem("RGB interleaved (8-bit)", 3);
    const int chIdx = channelCombo->findData(guessChannels);
    if (chIdx >= 0) {
        channelCombo->setCurrentIndex(chIdx);
    }

    form->addRow("File Size:", new QLabel(QString("%1 bytes").arg(fileSize), &dialog));
    form->addRow("Width:", widthSpin);
    form->addRow("Height:", heightSpin);
    form->addRow("Channels:", channelCombo);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    form->addRow(buttons);

    if (dialog.exec() != QDialog::Accepted) {
        if (errorOut) errorOut->clear();
        return false;
    }

    return fic::qt::loadRawImageFile(
        path, widthSpin->value(), heightSpin->value(), channelCombo->currentData().toInt(), out, errorOut);
}

void MainWindow::onColorModeChanged() {
    if (isBusy() || m_sourceKind != SourceKind::Image || m_loadedImage.isNull()) {
        return;
    }
    updateSourceFromLoadedImage();
}

namespace {
QString colorSpaceLabel(fic::ColorSpace cs) {
    switch (cs) {
    case fic::ColorSpace::Grayscale: return "Grayscale";
    case fic::ColorSpace::Rgb:       return "RGB";
    case fic::ColorSpace::YCbCr420:  return "YCbCr 4:2:0";
    }
    return "Unknown";
}
} // namespace

void MainWindow::updateSourceFromLoadedImage() {
    const fic::ColorSpace cs = currentColorSpace();
    const fic::qt::ColorMode mode = (cs == fic::ColorSpace::Grayscale)
        ? fic::qt::ColorMode::Grayscale
        : fic::qt::ColorMode::Rgb;
    m_originalImage = (mode == fic::qt::ColorMode::Grayscale)
        ? m_loadedImage.convertToFormat(QImage::Format_Grayscale8)
        : m_loadedImage.convertToFormat(QImage::Format_RGB888);
    m_sourceImage = fic::qt::toImage(m_originalImage, mode);
    m_reconstructedImage = QImage();
    m_compressed = {};

    m_colorModeCombo->setEnabled(true);
    m_encodeBtn->setEnabled(true);
    m_saveFicBtn->setEnabled(false);
    m_saveImgBtn->setEnabled(false);
    m_progressBar->setValue(0);

    m_metricsLabel->setText(
        QString("Loaded %1 x %2 px (%3)")
            .arg(m_originalImage.width())
            .arg(m_originalImage.height())
            .arg(colorSpaceLabel(cs)));
    updatePreviewLabels();
}

void MainWindow::onEncodeClicked() {
    if (m_sourceKind != SourceKind::Image || m_sourceImage.empty()) {
        return;
    }

    joinWorker();

    fic::CompressionParams params;
    params.rangeSize = m_rangeSizeCombo->currentData().toInt();
    params.domainStep = m_domainStepSpin->value();
    params.colorSpace = currentColorSpace();
    const int decodeIters = m_iterationsSpin->value();

    const fic::Image inputCopy = m_sourceImage;
    m_cancelRequested.store(false);
    m_lastCompletedBlocks = 0;
    const std::uint64_t jobGen = ++m_jobGeneration;
    setBusy(true);
    m_progressBar->setValue(0);
    statusBar()->showMessage("Encoding...");

    m_worker = std::thread([this, inputCopy, params, decodeIters, jobGen]() {
        const auto t0 = std::chrono::steady_clock::now();
        auto compressed = fic::encode(
            inputCopy,
            params,
            [this, jobGen](int done, int total) {
                const int pct = total > 0 ? static_cast<int>(100.0 * done / total) : 0;
                QMetaObject::invokeMethod(this, [this, jobGen, pct, done, total]() {
                    if (jobGen != m_jobGeneration) {
                        return;
                    }
                    const int monotonicDone = std::max(m_lastCompletedBlocks, done);
                    const int monotonicPct = std::max(m_progressBar->value(), pct);
                    m_lastCompletedBlocks = monotonicDone;
                    m_progressBar->setValue(monotonicPct);
                    statusBar()->showMessage(
                        QString("Encoding block %1 / %2 (%3%)").arg(monotonicDone).arg(total).arg(monotonicPct));
                }, Qt::QueuedConnection);
            },
            &m_cancelRequested);
        const auto t1 = std::chrono::steady_clock::now();

        if (m_cancelRequested.load() || compressed.empty()) {
            const bool wasCanceled = m_cancelRequested.load();
            QMetaObject::invokeMethod(this, [this, jobGen, wasCanceled]() {
                if (jobGen != m_jobGeneration) {
                    return;
                }
                setBusy(false);
                m_progressBar->setValue(0);
                statusBar()->showMessage(wasCanceled
                    ? "Canceled"
                    : "Encoding failed (image may be too small for selected mode; try RGB)");
            }, Qt::QueuedConnection);
            return;
        }

        const auto t2 = std::chrono::steady_clock::now();
        const fic::Image decoded = fic::decode(compressed, decodeIters);
        const auto t3 = std::chrono::steady_clock::now();

        const double psnr = fic::computePsnr(inputCopy, decoded);
        const auto encodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        const auto decodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();
        const QImage reconstructed = fic::qt::toQImage(decoded);

        QMetaObject::invokeMethod(this, [this, jobGen, compressed = std::move(compressed), reconstructed, psnr, encodeMs, decodeMs]() mutable {
            if (jobGen != m_jobGeneration) {
                return;
            }
            m_compressed = std::move(compressed);
            m_reconstructedImage = reconstructed;
            setBusy(false);
            m_progressBar->setValue(100);

            const QString psnrText = std::isinf(psnr) ? "Inf" : QString::number(psnr, 'f', 2);
            m_metricsLabel->setText(
                QString("%1x%2 (%3) | Blocks: %4 | Encode: %5 ms | Decode: %6 ms | PSNR: %7 dB")
                    .arg(m_compressed.width)
                    .arg(m_compressed.height)
                    .arg(colorSpaceLabel(m_compressed.colorSpace))
                    .arg(m_compressed.totalBlocks())
                    .arg(encodeMs)
                    .arg(decodeMs)
                    .arg(psnrText));
            statusBar()->showMessage("Done");
            updatePreviewLabels();
        }, Qt::QueuedConnection);
    });
}

void MainWindow::onCancelClicked() {
    m_cancelRequested.store(true);
    statusBar()->showMessage("Canceling...");
}

void MainWindow::onRedecodeChanged() {
    if (isBusy() || m_compressed.empty()) {
        return;
    }

    const fic::Image decoded = fic::decode(m_compressed, m_iterationsSpin->value());
    m_reconstructedImage = fic::qt::toQImage(decoded);
    if (m_sourceKind == SourceKind::Image && !m_sourceImage.empty()) {
        const double psnr = fic::computePsnr(m_sourceImage, decoded);
        const QString psnrText = std::isinf(psnr) ? "Inf" : QString::number(psnr, 'f', 2);
        statusBar()->showMessage(QString("Re-decoded (%1 iters) | PSNR: %2 dB")
                                     .arg(m_iterationsSpin->value())
                                     .arg(psnrText));
    }
    updatePreviewLabels();
}

void MainWindow::onSaveFic() {
    if (m_compressed.empty()) {
        return;
    }

    const QString path = QFileDialog::getSaveFileName(
        this, "Save Compressed Fractal Image", "output.fic", "Fractal Image (*.fic)");
    if (path.isEmpty()) {
        return;
    }

    std::string err;
    if (!fic::saveCompressed(m_compressed, path.toStdString(), &err)) {
        QMessageBox::warning(this, "Save Error", QString::fromStdString(err));
        return;
    }
    statusBar()->showMessage("Saved: " + path);
}

void MainWindow::onOpenFic() {
    const QString path = QFileDialog::getOpenFileName(
        this, "Open Compressed Fractal Image", QString(), "Fractal Image (*.fic)");
    if (path.isEmpty()) {
        return;
    }

    fic::CompressedImage loaded;
    std::string err;
    if (!fic::loadCompressed(path.toStdString(), loaded, &err)) {
        QMessageBox::warning(this, "Open Error", QString::fromStdString(err));
        return;
    }

    m_sourceKind = SourceKind::Fic;
    m_loadedImage = QImage();
    m_sourceImage = {};
    m_originalImage = QImage();
    m_compressed = std::move(loaded);

    setColorModeCombo(m_compressed.colorSpace);
    m_colorModeCombo->setEnabled(false);
    m_encodeBtn->setEnabled(false);

    const fic::Image decoded = fic::decode(m_compressed, m_iterationsSpin->value());
    m_reconstructedImage = fic::qt::toQImage(decoded);
    m_saveFicBtn->setEnabled(true);
    m_saveImgBtn->setEnabled(!m_reconstructedImage.isNull());
    m_progressBar->setValue(0);

    m_metricsLabel->setText(
        QString("Loaded .fic: %1x%2 (%3) | Range: %4 | Step: %5 | Blocks: %6")
            .arg(m_compressed.width)
            .arg(m_compressed.height)
            .arg(colorSpaceLabel(m_compressed.colorSpace))
            .arg(m_compressed.rangeSize)
            .arg(m_compressed.domainStep)
            .arg(m_compressed.totalBlocks()));
    statusBar()->showMessage("Loaded: " + path);
    updatePreviewLabels();
}

void MainWindow::onSaveReconstructed() {
    if (m_reconstructedImage.isNull()) {
        return;
    }

    QString selectedFilter;
    QString path = QFileDialog::getSaveFileName(
        this,
        "Save Reconstructed Image",
        "reconstructed.png",
        fic::qt::buildSaveFileFilter(),
        &selectedFilter);
    if (path.isEmpty()) {
        return;
    }

    if (QFileInfo(path).suffix().isEmpty()) {
        const QString defaultExt = fic::qt::defaultExtensionForFilter(selectedFilter);
        if (!defaultExt.isEmpty()) {
            path += "." + defaultExt;
        }
    }

    QString err;
    if (!fic::qt::saveImageFile(m_reconstructedImage, path, &err)) {
        QMessageBox::warning(this, "Save Error", err);
        return;
    }
    statusBar()->showMessage("Saved: " + path);
}

void MainWindow::setColorModeCombo(fic::ColorSpace mode) {
    const int idx = m_colorModeCombo->findData(static_cast<int>(mode));
    if (idx >= 0) {
        const QSignalBlocker blocker(m_colorModeCombo);
        m_colorModeCombo->setCurrentIndex(idx);
    }
}

fic::ColorSpace MainWindow::currentColorSpace() const {
    return static_cast<fic::ColorSpace>(m_colorModeCombo->currentData().toInt());
}

bool MainWindow::isBusy() const noexcept {
    return m_busy;
}

void MainWindow::updatePreviewLabels() {
    if (!m_originalImage.isNull()) {
        const QPixmap px = QPixmap::fromImage(m_originalImage)
                               .scaled(m_originalLabel->size(), Qt::KeepAspectRatio, Qt::FastTransformation);
        m_originalLabel->setPixmap(px);
    } else {
        m_originalLabel->clear();
        m_originalLabel->setText("No image loaded");
    }

    if (!m_reconstructedImage.isNull()) {
        const QPixmap px = QPixmap::fromImage(m_reconstructedImage)
                               .scaled(m_reconstructedLabel->size(), Qt::KeepAspectRatio, Qt::FastTransformation);
        m_reconstructedLabel->setPixmap(px);
    } else {
        m_reconstructedLabel->clear();
        m_reconstructedLabel->setText("No image loaded");
    }
}

void MainWindow::setBusy(bool busy) {
    m_busy = busy;
    const bool hasImageSource = (m_sourceKind == SourceKind::Image && !m_sourceImage.empty());
    m_openBtn->setEnabled(!busy);
    m_openFicBtn->setEnabled(!busy);
    m_colorModeCombo->setEnabled(!busy && hasImageSource);
    m_rangeSizeCombo->setEnabled(!busy);
    m_domainStepSpin->setEnabled(!busy);
    m_encodeBtn->setEnabled(!busy && hasImageSource);
    m_cancelBtn->setEnabled(busy);
    m_saveFicBtn->setEnabled(!busy && !m_compressed.empty());
    m_saveImgBtn->setEnabled(!busy && !m_reconstructedImage.isNull());
}

void MainWindow::joinWorker() {
    if (m_worker.joinable()) {
        m_worker.join();
    }
}
