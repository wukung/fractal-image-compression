#include "app/MainWindow.h"
#include "core/Codec.h"
#include "core/ComputeBackend.h"
#include "core/DomainSearch.h"
#include "qt/ImageIO.h"

#include <QAbstractItemView>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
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
#include <QStandardItemModel>
#include <QStatusBar>
#include <QTimer>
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
    stopDecodeAnimation();
    m_cancelRequested.store(true);
    joinWorker();
}

void MainWindow::buildUi() {
    auto* central = new QWidget(this);
    auto* rootLayout = new QVBoxLayout(central);

    // Top control bar
    auto* controlsBox = new QGroupBox("Compression Settings", central);
    auto* controlsRows = new QVBoxLayout(controlsBox);
    auto* controlsLayout = new QHBoxLayout();
    auto* optionsLayout = new QHBoxLayout();
    controlsRows->addLayout(controlsLayout);
    controlsRows->addLayout(optionsLayout);

    m_openBtn = new QPushButton("Open Image", controlsBox);
    m_openFicBtn = new QPushButton("Open .fic", controlsBox);

    m_colorModeCombo = new QComboBox(controlsBox);
    m_colorModeCombo->addItem("RGB", static_cast<int>(fic::ColorSpace::Rgb));
    m_colorModeCombo->addItem("YCbCr 4:2:0", static_cast<int>(fic::ColorSpace::YCbCr420));
    m_colorModeCombo->addItem("Grayscale", static_cast<int>(fic::ColorSpace::Grayscale));
    m_colorModeCombo->setEnabled(false);

    const fic::HardwareInfo& hw = fic::detectHardware();
    m_backendCombo = new QComboBox(controlsBox);
    m_backendCombo->addItem(
        QString("Auto (%1)").arg(QString::fromUtf8(fic::backendShortKey(hw.preferredBackend))),
        static_cast<int>(fic::ComputeBackend::Auto));
    const fic::ComputeBackend allBackends[] = {
        fic::ComputeBackend::AppleMetal,
        fic::ComputeBackend::AppleAccelerate,
        fic::ComputeBackend::NvidiaCuda,
        fic::ComputeBackend::IntelOneMkl,
        fic::ComputeBackend::Cpu,
    };
    auto* backendModel = qobject_cast<QStandardItemModel*>(m_backendCombo->model());
    for (fic::ComputeBackend b : allBackends) {
        const bool avail = fic::isBackendAvailable(b);
        const QString label = QString::fromUtf8(fic::backendName(b))
            + (avail ? QString() : QString(" (Unavailable)"));
        const int idx = m_backendCombo->count();
        m_backendCombo->addItem(label, static_cast<int>(b));
        if (!avail && backendModel) {
            if (auto* item = backendModel->item(idx)) {
                item->setEnabled(false);
            }
        }
    }
    m_backendCombo->setToolTip(QString("Detected: %1").arg(QString::fromStdString(hw.summary)));
    // Keep the toolbar narrow; the popup still shows full backend names.
    m_backendCombo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    m_backendCombo->setMinimumContentsLength(12);
    m_backendCombo->view()->setMinimumWidth(m_backendCombo->view()->sizeHintForColumn(0) + 24);

    m_rangeSizeCombo = new QComboBox(controlsBox);
    m_rangeSizeCombo->addItem("4 x 4", 4);
    m_rangeSizeCombo->addItem("8 x 8", 8);

    m_searchCombo = new QComboBox(controlsBox);
    for (fic::SearchStrategy strategy : fic::availableSearchStrategies()) {
        m_searchCombo->addItem(
            QString::fromUtf8(fic::searchStrategyName(strategy)), static_cast<int>(strategy));
    }
    m_searchCombo->setToolTip(
        "Every strategy except Exhaustive runs on the CPU. Norm-Pruned gives the same quality as "
        "Exhaustive; Fisher, Fast, and KD-Tree trade a little PSNR for speed. KD-Tree gains the most "
        "with small domain steps.");

    m_partitionCombo = new QComboBox(controlsBox);
    m_partitionCombo->addItem("Uniform", static_cast<int>(fic::PartitionMode::Uniform));
    m_partitionCombo->addItem("Quadtree", static_cast<int>(fic::PartitionMode::Quadtree));
    m_partitionCombo->setToolTip(
        "Quadtree uses large blocks where they fit well and splits the others down to the range size. "
        "Runs on the CPU.");

    m_maxRangeCombo = new QComboBox(controlsBox);
    for (int size : {8, 16, 32}) {
        m_maxRangeCombo->addItem(QString("%1 x %1").arg(size), size);
    }
    m_maxRangeCombo->setCurrentIndex(m_maxRangeCombo->findData(fic::CompressionParams{}.maxRangeSize));
    m_maxRangeCombo->setToolTip("Largest quadtree block");

    m_toleranceSpin = new QDoubleSpinBox(controlsBox);
    m_toleranceSpin->setRange(0.0, 50.0);
    m_toleranceSpin->setDecimals(1);
    m_toleranceSpin->setValue(static_cast<double>(fic::CompressionParams{}.quadtreeTolerance));
    m_toleranceSpin->setToolTip("Quadtree blocks with a higher RMS error are split. Lower is better but larger.");

    m_deblockCheck = new QCheckBox("Deblock", controlsBox);
    m_deblockCheck->setToolTip(
        "Smooth the seams of blocks of 8 x 8 and larger after decoding. Does not change the .fic file.");

    m_domainStepSpin = new QSpinBox(controlsBox);
    m_domainStepSpin->setRange(1, 16);
    m_domainStepSpin->setValue(4);

    m_iterationsSpin = new QSpinBox(controlsBox);
    m_iterationsSpin->setRange(1, 20);
    m_iterationsSpin->setValue(10);

    m_iterDelaySpin = new QDoubleSpinBox(controlsBox);
    m_iterDelaySpin->setRange(0.0, 10.0);
    m_iterDelaySpin->setDecimals(2);
    m_iterDelaySpin->setSingleStep(0.1);
    m_iterDelaySpin->setValue(1.0);
    m_iterDelaySpin->setSuffix(" s");
    m_iterDelaySpin->setToolTip("Pause between reconstruction iterations (0 = instant)");

    m_encodeBtn = new QPushButton("Compress && Decode", controlsBox);
    m_encodeBtn->setEnabled(false);

    m_cancelBtn = new QPushButton("Cancel", controlsBox);
    m_cancelBtn->setEnabled(false);

    m_replayBtn = new QPushButton("Replay", controlsBox);
    m_replayBtn->setEnabled(false);

    m_saveFicBtn = new QPushButton("Save .fic", controlsBox);
    m_saveFicBtn->setEnabled(false);

    m_saveImgBtn = new QPushButton("Save Image", controlsBox);
    m_saveImgBtn->setEnabled(false);

    controlsLayout->addWidget(m_openBtn);
    controlsLayout->addWidget(m_openFicBtn);
    controlsLayout->addSpacing(12);
    controlsLayout->addWidget(new QLabel("Mode:", controlsBox));
    controlsLayout->addWidget(m_colorModeCombo);
    controlsLayout->addWidget(new QLabel("Backend:", controlsBox));
    controlsLayout->addWidget(m_backendCombo);
    controlsLayout->addWidget(new QLabel("Search:", controlsBox));
    controlsLayout->addWidget(m_searchCombo);
    const auto addOption = [&](const char* label, QWidget* widget) {
        optionsLayout->addWidget(new QLabel(label, controlsBox));
        optionsLayout->addWidget(widget);
    };
    addOption("Partition:", m_partitionCombo);
    addOption("Range:", m_rangeSizeCombo);
    addOption("Max Range:", m_maxRangeCombo);
    addOption("Tolerance:", m_toleranceSpin);
    addOption("Domain Step:", m_domainStepSpin);
    optionsLayout->addSpacing(12);
    addOption("Decode Iters:", m_iterationsSpin);
    addOption("Delay:", m_iterDelaySpin);
    optionsLayout->addWidget(m_deblockCheck);
    optionsLayout->addStretch();
    controlsLayout->addSpacing(12);
    controlsLayout->addWidget(m_encodeBtn);
    controlsLayout->addWidget(m_cancelBtn);
    controlsLayout->addWidget(m_replayBtn);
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

    m_decodeTimer = new QTimer(this);
    connect(m_decodeTimer, &QTimer::timeout, this, &MainWindow::onDecodeStepTick);

    connect(m_openBtn, &QPushButton::clicked, this, &MainWindow::onOpenImage);
    connect(m_encodeBtn, &QPushButton::clicked, this, &MainWindow::onEncodeClicked);
    connect(m_cancelBtn, &QPushButton::clicked, this, &MainWindow::onCancelClicked);
    connect(m_replayBtn, &QPushButton::clicked, this, &MainWindow::onReplayClicked);
    connect(m_saveFicBtn, &QPushButton::clicked, this, &MainWindow::onSaveFic);
    connect(m_openFicBtn, &QPushButton::clicked, this, &MainWindow::onOpenFic);
    connect(m_saveImgBtn, &QPushButton::clicked, this, &MainWindow::onSaveReconstructed);
    connect(m_searchCombo, &QComboBox::currentIndexChanged, this, &MainWindow::updateOptionsEnabled);
    connect(m_partitionCombo, &QComboBox::currentIndexChanged, this, &MainWindow::updateOptionsEnabled);
    connect(m_deblockCheck, &QCheckBox::toggled, this, &MainWindow::onDeblockToggled);
    connect(m_iterationsSpin, &QSpinBox::valueChanged, this, &MainWindow::onRedecodeChanged);
    connect(m_iterDelaySpin, &QDoubleSpinBox::valueChanged, this, &MainWindow::onIterDelayChanged);
    connect(m_colorModeCombo, &QComboBox::currentIndexChanged, this, &MainWindow::onColorModeChanged);
    updateOptionsEnabled();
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
    stopDecodeAnimation();
    m_decoder.reset();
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
    m_lastEncodeMs = -1;

    m_colorModeCombo->setEnabled(true);
    m_encodeBtn->setEnabled(true);
    m_replayBtn->setEnabled(false);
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

    stopDecodeAnimation();
    m_decodedFrame = {};
    joinWorker();

    fic::CompressionParams params;
    params.rangeSize = m_rangeSizeCombo->currentData().toInt();
    params.domainStep = m_domainStepSpin->value();
    params.colorSpace = currentColorSpace();
    params.backend = currentBackend();
    params.searchStrategy = currentSearchStrategy();
    params.partition = currentPartition();
    params.maxRangeSize = m_maxRangeCombo->currentData().toInt();
    params.quadtreeTolerance = static_cast<float>(m_toleranceSpin->value());
    m_lastBackend = fic::ComputeBackend::Cpu;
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
        fic::CompressedImage compressed;
        std::string encodeError;
        try {
            compressed = fic::encode(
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
                &m_cancelRequested,
                &encodeError);
        } catch (const std::exception& ex) {
            encodeError = ex.what();
        }
        const auto t1 = std::chrono::steady_clock::now();

        if (!encodeError.empty() || m_cancelRequested.load() || compressed.empty()) {
            const bool wasCanceled = m_cancelRequested.load();
            QMetaObject::invokeMethod(this, [this, jobGen, wasCanceled, encodeError]() {
                if (jobGen != m_jobGeneration) {
                    return;
                }
                setBusy(false);
                m_progressBar->setValue(0);
                if (wasCanceled) {
                    statusBar()->showMessage("Canceled");
                } else {
                    statusBar()->showMessage(encodeError.empty()
                        ? QString("Encoding failed")
                        : QString("Encoding failed: %1").arg(QString::fromStdString(encodeError)));
                }
            }, Qt::QueuedConnection);
            return;
        }

        const auto encodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

        QMetaObject::invokeMethod(this, [this, jobGen, compressed = std::move(compressed), decodeIters, encodeMs]() mutable {
            if (jobGen != m_jobGeneration) {
                return;
            }
            m_compressed = std::move(compressed);
            m_lastBackend = m_compressed.backendUsed;
            setBusy(false);
            m_progressBar->setValue(100);
            startDecodeAnimation(decodeIters, encodeMs);
        }, Qt::QueuedConnection);
    });
}

void MainWindow::onCancelClicked() {
    if (isBusy()) {
        stopDecodeAnimation();
        m_cancelRequested.store(true);
        statusBar()->showMessage("Canceling...");
        return;
    }
    if (m_decodeTimer && m_decodeTimer->isActive()) {
        stopDecodeAnimation();
        statusBar()->showMessage("Playback stopped");
    }
}

void MainWindow::onRedecodeChanged() {
    if (isBusy() || m_compressed.empty()) {
        return;
    }

    startDecodeAnimation(m_iterationsSpin->value(), m_lastEncodeMs);
}

void MainWindow::onReplayClicked() {
    if (isBusy() || m_compressed.empty()) {
        return;
    }

    startDecodeAnimation(m_iterationsSpin->value(), m_lastEncodeMs);
}

void MainWindow::onIterDelayChanged(double seconds) {
    if (!m_decodeTimer || !m_decodeTimer->isActive()) {
        return;
    }
    const int ms = static_cast<int>(std::lround(seconds * 1000.0));
    if (ms <= 0) {
        finishDecodeAnimationImmediately();
    } else {
        m_decodeTimer->setInterval(ms);
    }
}

fic::PostFilter MainWindow::currentPostFilter() const {
    return m_deblockCheck->isChecked() ? fic::PostFilter::Deblock : fic::PostFilter::None;
}

void MainWindow::onDeblockToggled() {
    if (isBusy() || !m_decoder || !m_decoder->isValid()) {
        return;
    }
    // The filter only affects the output, so show the current iteration again.
    m_decoder->setPostFilter(currentPostFilter());
    const auto decodeDuration = m_accumDecodeDuration;
    presentDecodedFrame(!m_decodeTimer->isActive());
    m_accumDecodeDuration = decodeDuration; // Toggling repeatedly must not add up
}

void MainWindow::startDecodeAnimation(int totalIters, qint64 encodeMs) {
    stopDecodeAnimation();
    if (m_compressed.empty()) {
        return;
    }

    m_lastEncodeMs = encodeMs;
    m_decodeTargetIters = std::max(1, totalIters);
    m_accumDecodeDuration = {};
    m_decoder.reset(); // Release the previous planes before allocating new ones.
    m_decodedFrame = {};
    m_decoder = std::make_unique<fic::Decoder>(m_compressed, 0, currentPostFilter());
    if (!m_decoder->isValid()) {
        failDecode();
        return;
    }

    const int delayMs = static_cast<int>(std::lround(m_iterDelaySpin->value() * 1000.0));
    if (delayMs <= 0) {
        finishDecodeAnimationImmediately();
        return;
    }

    // Show the first iteration immediately, then advance on timer ticks.
    onDecodeStepTick();
    if (m_decoder && m_decoder->iteration() < m_decodeTargetIters) {
        m_decodeTimer->start(delayMs);
        m_cancelBtn->setEnabled(true);
    }
}

void MainWindow::finishDecodeAnimationImmediately() {
    stopDecodeAnimation();
    if (!m_decoder || !m_decoder->isValid()) {
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    while (m_decoder->iteration() < m_decodeTargetIters) {
        if (!m_decoder->stepOne()) {
            break;
        }
    }
    m_accumDecodeDuration += std::chrono::steady_clock::now() - t0;
    presentDecodedFrame(true);
}

// Shows the decoder's current iteration and its metrics.
void MainWindow::presentDecodedFrame(bool finalStep) {
    const auto t0 = std::chrono::steady_clock::now();
    m_decoder->currentImage(m_decodedFrame);
    if (m_decodedFrame.empty()) {
        failDecode();
        return;
    }
    m_accumDecodeDuration += std::chrono::steady_clock::now() - t0;

    m_reconstructedImage = fic::qt::toQImage(m_decodedFrame);
    if (m_reconstructedImage.isNull()) {
        failDecode();
        return;
    }
    m_saveImgBtn->setEnabled(true);
    const double psnr = (m_sourceKind == SourceKind::Image && !m_sourceImage.empty())
        ? fic::computePsnr(m_sourceImage, m_decodedFrame)
        : -1.0;
    if (finalStep) {
        m_decodedFrame = {};
        stopDecodeAnimation();
    }
    const qint64 decodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(m_accumDecodeDuration).count();
    updateDecodeMetrics(psnr, decodeMs, finalStep);
    updateReconstructedPreview();
}

void MainWindow::stopDecodeAnimation() {
    if (m_decodeTimer) {
        m_decodeTimer->stop();
    }
    if (m_cancelBtn && !m_busy) {
        m_cancelBtn->setEnabled(false);
    }
}

// Drops the previous reconstruction too, so the preview and "Save Image" never
// show a result that does not belong to the current m_compressed.
void MainWindow::failDecode() {
    stopDecodeAnimation();
    m_decoder.reset();
    m_decodedFrame = {};
    m_reconstructedImage = QImage();
    m_saveImgBtn->setEnabled(false);
    m_metricsLabel->clear();
    updateReconstructedPreview();
    statusBar()->showMessage("Decoding failed: not enough memory for this image");
}

void MainWindow::onDecodeStepTick() {
    if (!m_decoder || !m_decoder->isValid()) {
        stopDecodeAnimation();
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const bool stepped = m_decoder->stepOne();
    if (!stepped) {
        stopDecodeAnimation();
        return;
    }
    m_accumDecodeDuration += std::chrono::steady_clock::now() - t0;
    presentDecodedFrame(m_decoder->iteration() >= m_decodeTargetIters);
}

void MainWindow::updateDecodeMetrics(double psnr, qint64 decodeMs, bool finalStep) {
    const int curIter = m_decoder ? m_decoder->iteration() : m_decodeTargetIters;
    const QString modeText = colorSpaceLabel(m_compressed.colorSpace);

    const std::size_t ficBytes = fic::serializedSizeBytes(m_compressed);
    const double totalPixels = static_cast<double>(m_compressed.width) * static_cast<double>(m_compressed.height);
    const double bpp = (totalPixels > 0.0) ? (static_cast<double>(ficBytes) * 8.0 / totalPixels) : 0.0;
    const double rawBytes = totalPixels * (m_compressed.colorSpace == fic::ColorSpace::Grayscale ? 1.0 : 3.0);
    const double ratio = (ficBytes > 0) ? (rawBytes / static_cast<double>(ficBytes)) : 0.0;
    const QString bppText = QString::number(bpp, 'f', 2);
    const QString ratioText = QString::number(ratio, 'f', 2);

    QString parts = QString("%1x%2 (%3) | Blocks: %4 | Iter: %5/%6 | Bitrate: %7 bpp | Ratio: %8:1")
                        .arg(m_compressed.width)
                        .arg(m_compressed.height)
                        .arg(modeText)
                        .arg(m_compressed.totalBlocks())
                        .arg(curIter)
                        .arg(m_decodeTargetIters)
                        .arg(bppText)
                        .arg(ratioText);
    if (m_lastEncodeMs >= 0) {
        parts += QString(" | Encode: %1 ms (%2)")
                     .arg(m_lastEncodeMs)
                     .arg(QString::fromUtf8(fic::backendName(m_lastBackend)));
    }
    parts += QString(" | Decode: %1 ms").arg(decodeMs);
    if (psnr >= 0.0) {
        const QString psnrText = std::isinf(psnr) ? "Inf" : QString::number(psnr, 'f', 2);
        parts += QString(" | PSNR: %1 dB").arg(psnrText);
    }

    m_metricsLabel->setText(parts);
    const bool stoppedEarly = finalStep && curIter < m_decodeTargetIters;
    statusBar()->showMessage(stoppedEarly
        ? QString("Playback stopped")
        : finalStep
        ? QString("Done | Bitrate: %1 bpp | Ratio: %2:1").arg(bppText, ratioText)
        : QString("Reconstructing iteration %1 / %2... | Bitrate: %3 bpp | Ratio: %4:1")
              .arg(curIter)
              .arg(m_decodeTargetIters)
              .arg(bppText, ratioText));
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
    m_reconstructedImage = QImage();
    m_compressed = std::move(loaded);

    setColorModeCombo(m_compressed.colorSpace);
    m_colorModeCombo->setEnabled(false);
    m_encodeBtn->setEnabled(false);
    m_replayBtn->setEnabled(true);
    m_saveFicBtn->setEnabled(true);
    m_saveImgBtn->setEnabled(false);
    m_progressBar->setValue(0);

    updateOriginalPreview();
    statusBar()->showMessage("Loaded: " + path);
    startDecodeAnimation(m_iterationsSpin->value(), -1);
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

fic::SearchStrategy MainWindow::currentSearchStrategy() const {
    return static_cast<fic::SearchStrategy>(m_searchCombo->currentData().toInt());
}

fic::PartitionMode MainWindow::currentPartition() const {
    return static_cast<fic::PartitionMode>(m_partitionCombo->currentData().toInt());
}

void MainWindow::updateOptionsEnabled() {
    const bool quadtree = currentPartition() == fic::PartitionMode::Quadtree;
    // Settings without an accelerated implementation ignore the backend selection.
    m_backendCombo->setEnabled(
        !m_busy && fic::supportsAcceleratedBackend(currentPartition(), currentSearchStrategy()));
    m_maxRangeCombo->setEnabled(!m_busy && quadtree);
    m_toleranceSpin->setEnabled(!m_busy && quadtree);
}

fic::ComputeBackend MainWindow::currentBackend() const {
    if (!m_backendCombo) {
        return fic::ComputeBackend::Auto;
    }
    return static_cast<fic::ComputeBackend>(m_backendCombo->currentData().toInt());
}

bool MainWindow::isBusy() const noexcept {
    return m_busy;
}

void MainWindow::updatePreviewLabels() {
    updateOriginalPreview();
    updateReconstructedPreview();
}

void MainWindow::updateOriginalPreview() {
    if (!m_originalImage.isNull()) {
        // Scale first so only the small preview is converted to a pixmap.
        const QPixmap px = QPixmap::fromImage(
            m_originalImage.scaled(m_originalLabel->size(), Qt::KeepAspectRatio, Qt::FastTransformation));
        m_originalLabel->setPixmap(px);
    } else {
        m_originalLabel->clear();
        m_originalLabel->setText("No image loaded");
    }
}

void MainWindow::updateReconstructedPreview() {
    if (!m_reconstructedImage.isNull()) {
        // Scale first so only the small preview is converted to a pixmap.
        const QPixmap px = QPixmap::fromImage(
            m_reconstructedImage.scaled(m_reconstructedLabel->size(), Qt::KeepAspectRatio, Qt::FastTransformation));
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
    m_searchCombo->setEnabled(!busy);
    m_partitionCombo->setEnabled(!busy);
    m_deblockCheck->setEnabled(!busy);
    updateOptionsEnabled();
    m_rangeSizeCombo->setEnabled(!busy);
    m_domainStepSpin->setEnabled(!busy);
    m_encodeBtn->setEnabled(!busy && hasImageSource);
    m_cancelBtn->setEnabled(busy);
    m_replayBtn->setEnabled(!busy && !m_compressed.empty());
    m_saveFicBtn->setEnabled(!busy && !m_compressed.empty());
    m_saveImgBtn->setEnabled(!busy && !m_reconstructedImage.isNull());
}

void MainWindow::joinWorker() {
    if (m_worker.joinable()) {
        m_worker.join();
    }
}
