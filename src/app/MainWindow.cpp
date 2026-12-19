#include "app/MainWindow.h"
#include "core/Codec.h"

#include <QComboBox>
#include <QFileDialog>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QMetaObject>
#include <QPixmap>
#include <QProgressBar>
#include <QPushButton>
#include <QResizeEvent>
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

    m_saveImgBtn = new QPushButton("Save PNG", controlsBox);
    m_saveImgBtn->setEnabled(false);

    controlsLayout->addWidget(m_openBtn);
    controlsLayout->addWidget(m_openFicBtn);
    controlsLayout->addSpacing(12);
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

    splitter->addWidget(makeImagePane("Original (Grayscale)", m_originalLabel));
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
        "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All Files (*)");
    if (path.isEmpty()) {
        return;
    }

    QImage loaded(path);
    if (loaded.isNull()) {
        QMessageBox::warning(this, "Error", "Failed to load image:\n" + path);
        return;
    }

    m_originalImage = loaded.convertToFormat(QImage::Format_Grayscale8);
    m_sourceGray = toGrayImage(m_originalImage);
    m_reconstructedImage = QImage();
    m_compressed = {};

    m_encodeBtn->setEnabled(true);
    m_saveFicBtn->setEnabled(false);
    m_saveImgBtn->setEnabled(false);
    m_progressBar->setValue(0);

    m_metricsLabel->setText(
        QString("Loaded %1 x %2 px").arg(m_originalImage.width()).arg(m_originalImage.height()));
    statusBar()->showMessage(path);
    updatePreviewLabels();
}

void MainWindow::onEncodeClicked() {
    if (m_sourceGray.empty()) {
        return;
    }

    joinWorker();

    fic::CompressionParams params;
    params.rangeSize = m_rangeSizeCombo->currentData().toInt();
    params.domainStep = m_domainStepSpin->value();
    const int decodeIters = m_iterationsSpin->value();

    const fic::GrayImage inputCopy = m_sourceGray;
    m_cancelRequested.store(false);
    setBusy(true);
    m_progressBar->setValue(0);
    statusBar()->showMessage("Encoding...");

    m_worker = std::thread([this, inputCopy, params, decodeIters]() {
        const auto t0 = std::chrono::steady_clock::now();
        auto compressed = fic::encode(
            inputCopy,
            params,
            [this](int done, int total) {
                const int pct = total > 0 ? static_cast<int>(100.0 * done / total) : 0;
                QMetaObject::invokeMethod(this, [this, pct, done, total]() {
                    m_progressBar->setValue(pct);
                    statusBar()->showMessage(
                        QString("Encoding block %1 / %2 (%3%)").arg(done).arg(total).arg(pct));
                }, Qt::QueuedConnection);
            },
            &m_cancelRequested);
        const auto t1 = std::chrono::steady_clock::now();

        if (m_cancelRequested.load() || compressed.transforms.empty()) {
            QMetaObject::invokeMethod(this, [this]() {
                setBusy(false);
                m_progressBar->setValue(0);
                statusBar()->showMessage("Canceled");
            }, Qt::QueuedConnection);
            return;
        }

        const auto t2 = std::chrono::steady_clock::now();
        const fic::GrayImage decoded = fic::decode(compressed, decodeIters);
        const auto t3 = std::chrono::steady_clock::now();

        const double psnr = fic::computePsnr(inputCopy, decoded);
        const auto encodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        const auto decodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();
        const QImage reconstructed = toQImage(decoded);

        QMetaObject::invokeMethod(this, [this, compressed = std::move(compressed), reconstructed, psnr, encodeMs, decodeMs]() mutable {
            m_compressed = std::move(compressed);
            m_reconstructedImage = reconstructed;
            setBusy(false);
            m_progressBar->setValue(100);
            m_saveFicBtn->setEnabled(true);
            m_saveImgBtn->setEnabled(true);

            const QString psnrText = std::isinf(psnr) ? "Inf" : QString::number(psnr, 'f', 2);
            m_metricsLabel->setText(
                QString("%1x%2 | Blocks: %3 | Encode: %4 ms | Decode: %5 ms | PSNR: %6 dB")
                    .arg(m_compressed.width)
                    .arg(m_compressed.height)
                    .arg(m_compressed.transforms.size())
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
    if (m_compressed.transforms.empty() || (m_worker.joinable() && m_cancelBtn->isEnabled())) {
        return;
    }

    const fic::GrayImage decoded = fic::decode(m_compressed, m_iterationsSpin->value());
    m_reconstructedImage = toQImage(decoded);
    if (!m_sourceGray.empty()) {
        const double psnr = fic::computePsnr(m_sourceGray, decoded);
        const QString psnrText = std::isinf(psnr) ? "Inf" : QString::number(psnr, 'f', 2);
        statusBar()->showMessage(QString("Re-decoded (%1 iters) | PSNR: %2 dB")
                                     .arg(m_iterationsSpin->value())
                                     .arg(psnrText));
    }
    updatePreviewLabels();
}

void MainWindow::onSaveFic() {
    if (m_compressed.transforms.empty()) {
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

    m_compressed = std::move(loaded);
    const fic::GrayImage decoded = fic::decode(m_compressed, m_iterationsSpin->value());
    m_reconstructedImage = toQImage(decoded);
    m_saveFicBtn->setEnabled(true);
    m_saveImgBtn->setEnabled(true);
    m_metricsLabel->setText(
        QString("Loaded .fic: %1x%2 | Range: %3 | Step: %4 | Blocks: %5")
            .arg(m_compressed.width)
            .arg(m_compressed.height)
            .arg(m_compressed.rangeSize)
            .arg(m_compressed.domainStep)
            .arg(m_compressed.transforms.size()));
    statusBar()->showMessage("Loaded: " + path);
    updatePreviewLabels();
}

void MainWindow::onSaveReconstructed() {
    if (m_reconstructedImage.isNull()) {
        return;
    }

    const QString path = QFileDialog::getSaveFileName(
        this, "Save Reconstructed Image", "reconstructed.png", "PNG (*.png);;BMP (*.bmp)");
    if (path.isEmpty()) {
        return;
    }

    if (!m_reconstructedImage.save(path)) {
        QMessageBox::warning(this, "Save Error", "Failed to save image:\n" + path);
        return;
    }
    statusBar()->showMessage("Saved: " + path);
}

void MainWindow::updatePreviewLabels() {
    if (!m_originalImage.isNull()) {
        const QPixmap px = QPixmap::fromImage(m_originalImage)
                               .scaled(m_originalLabel->size(), Qt::KeepAspectRatio, Qt::FastTransformation);
        m_originalLabel->setPixmap(px);
    }
    if (!m_reconstructedImage.isNull()) {
        const QPixmap px = QPixmap::fromImage(m_reconstructedImage)
                               .scaled(m_reconstructedLabel->size(), Qt::KeepAspectRatio, Qt::FastTransformation);
        m_reconstructedLabel->setPixmap(px);
    }
}

void MainWindow::setBusy(bool busy) {
    m_openBtn->setEnabled(!busy);
    m_openFicBtn->setEnabled(!busy);
    m_rangeSizeCombo->setEnabled(!busy);
    m_domainStepSpin->setEnabled(!busy);
    m_encodeBtn->setEnabled(!busy && !m_sourceGray.empty());
    m_cancelBtn->setEnabled(busy);
    m_saveFicBtn->setEnabled(!busy && !m_compressed.transforms.empty());
    m_saveImgBtn->setEnabled(!busy && !m_reconstructedImage.isNull());
}

void MainWindow::joinWorker() {
    if (m_worker.joinable()) {
        m_worker.join();
    }
}

fic::GrayImage MainWindow::toGrayImage(const QImage& image) {
    const QImage gray = image.convertToFormat(QImage::Format_Grayscale8);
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

QImage MainWindow::toQImage(const fic::GrayImage& image) {
    if (image.empty()) {
        return {};
    }

    QImage out(image.width, image.height, QImage::Format_Grayscale8);
    for (int y = 0; y < image.height; ++y) {
        uchar* line = out.scanLine(y);
        for (int x = 0; x < image.width; ++x) {
            const float v = std::clamp(image.at(x, y), 0.0f, 255.0f);
            line[x] = static_cast<uchar>(std::lround(v));
        }
    }
    return out;
}
