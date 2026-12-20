#pragma once

#include "core/Types.h"
#include "qt/ImageConv.h"

#include <QImage>
#include <QMainWindow>

#include <atomic>
#include <cstdint>
#include <thread>

class QComboBox;
class QLabel;
class QProgressBar;
class QPushButton;
class QSpinBox;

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
    void setColorModeCombo(fic::qt::ColorMode mode);
    [[nodiscard]] fic::qt::ColorMode currentColorMode() const;
    [[nodiscard]] bool isBusy() const noexcept;
    void updatePreviewLabels();
    void setBusy(bool busy);
    void joinWorker();

    QLabel* m_originalLabel = nullptr;
    QLabel* m_reconstructedLabel = nullptr;
    QLabel* m_metricsLabel = nullptr;
    QProgressBar* m_progressBar = nullptr;

    QComboBox* m_colorModeCombo = nullptr;
    QComboBox* m_rangeSizeCombo = nullptr;
    QSpinBox* m_domainStepSpin = nullptr;
    QSpinBox* m_iterationsSpin = nullptr;

    QPushButton* m_openBtn = nullptr;
    QPushButton* m_encodeBtn = nullptr;
    QPushButton* m_cancelBtn = nullptr;
    QPushButton* m_saveFicBtn = nullptr;
    QPushButton* m_openFicBtn = nullptr;
    QPushButton* m_saveImgBtn = nullptr;

    SourceKind m_sourceKind = SourceKind::None;
    QImage m_loadedImage;
    fic::Image m_sourceImage;
    fic::CompressedImage m_compressed;
    QImage m_originalImage;
    QImage m_reconstructedImage;

    bool m_busy = false;
    int m_lastCompletedBlocks = 0;
    std::uint64_t m_jobGeneration = 0;
    std::atomic<bool> m_cancelRequested{false};
    std::thread m_worker;
};
