#pragma once

#include "core/Types.h"
#include "qt/ImageConv.h"

#include <QImage>
#include <QMainWindow>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>

namespace fic {
class Decoder;
}

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTimer;

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

protected:
    void resizeEvent(QResizeEvent* event) override;

private slots:
    void onOpenImage();
    void onEncodeClicked();
    void onCancelClicked();
    void onSaveFic();
    void onOpenFic();
    void onSaveReconstructed();
    void onRedecodeChanged();
    void onReplayClicked();
    void onIterDelayChanged(double seconds);
    void onDecodeStepTick();
    void onDeblockToggled();
    void onColorModeChanged();

private:
    enum class SourceKind {
        None,
        Image,
        Fic,
    };

    void buildUi();
    bool promptHeaderlessRawDialog(const QString& path, QImage& out, QString* errorOut);
    void updateSourceFromLoadedImage();
    void startDecodeAnimation(int totalIters, qint64 encodeMs);
    void finishDecodeAnimationImmediately();
    void stopDecodeAnimation();
    void presentDecodedFrame(bool finalStep);
    void failDecode();
    void updateDecodeMetrics(double psnr, qint64 decodeMs, bool finalStep);
    void setColorModeCombo(fic::ColorSpace mode);
    [[nodiscard]] fic::ColorSpace currentColorSpace() const;
    [[nodiscard]] fic::ComputeBackend currentBackend() const;
    [[nodiscard]] fic::SearchStrategy currentSearchStrategy() const;
    [[nodiscard]] fic::PartitionMode currentPartition() const;
    [[nodiscard]] fic::PostFilter currentPostFilter() const;
    void updateOptionsEnabled();
    [[nodiscard]] bool isBusy() const noexcept;
    void updatePreviewLabels();
    void updateOriginalPreview();
    void updateReconstructedPreview();
    void setBusy(bool busy);
    void joinWorker();

    QLabel* m_originalLabel = nullptr;
    QLabel* m_reconstructedLabel = nullptr;
    QLabel* m_metricsLabel = nullptr;
    QProgressBar* m_progressBar = nullptr;

    QComboBox* m_colorModeCombo = nullptr;
    QComboBox* m_backendCombo = nullptr;
    QComboBox* m_searchCombo = nullptr;
    QComboBox* m_partitionCombo = nullptr;
    QComboBox* m_rangeSizeCombo = nullptr;
    QComboBox* m_maxRangeCombo = nullptr;
    QDoubleSpinBox* m_toleranceSpin = nullptr;
    QCheckBox* m_deblockCheck = nullptr;
    QSpinBox* m_domainStepSpin = nullptr;
    QSpinBox* m_iterationsSpin = nullptr;
    QDoubleSpinBox* m_iterDelaySpin = nullptr;

    QPushButton* m_openBtn = nullptr;
    QPushButton* m_encodeBtn = nullptr;
    QPushButton* m_cancelBtn = nullptr;
    QPushButton* m_replayBtn = nullptr;
    QPushButton* m_saveFicBtn = nullptr;
    QPushButton* m_openFicBtn = nullptr;
    QPushButton* m_saveImgBtn = nullptr;

    SourceKind m_sourceKind = SourceKind::None;
    QImage m_loadedImage;
    fic::Image m_sourceImage;
    fic::CompressedImage m_compressed;
    QImage m_originalImage;
    QImage m_reconstructedImage;

    QTimer* m_decodeTimer = nullptr;
    std::unique_ptr<fic::Decoder> m_decoder;
    fic::Image m_decodedFrame; // Reused between animation steps, released after the last one
    int m_decodeTargetIters = 0;
    qint64 m_lastEncodeMs = -1;
    fic::ComputeBackend m_lastBackend = fic::ComputeBackend::Auto;
    std::chrono::steady_clock::duration m_accumDecodeDuration{};

    bool m_busy = false;
    int m_lastCompletedBlocks = 0;
    std::uint64_t m_jobGeneration = 0;
    std::atomic<bool> m_cancelRequested{false};
    std::thread m_worker;
};
