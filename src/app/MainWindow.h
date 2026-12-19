#pragma once

#include "core/Types.h"

#include <QImage>
#include <QMainWindow>

#include <atomic>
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

private:
    void buildUi();
    void updatePreviewLabels();
    void setBusy(bool busy);
    void joinWorker();

    static fic::GrayImage toGrayImage(const QImage& image);
    static QImage toQImage(const fic::GrayImage& image);

    QLabel* m_originalLabel = nullptr;
    QLabel* m_reconstructedLabel = nullptr;
    QLabel* m_metricsLabel = nullptr;
    QProgressBar* m_progressBar = nullptr;

    QComboBox* m_rangeSizeCombo = nullptr;
    QSpinBox* m_domainStepSpin = nullptr;
    QSpinBox* m_iterationsSpin = nullptr;

    QPushButton* m_openBtn = nullptr;
    QPushButton* m_encodeBtn = nullptr;
    QPushButton* m_cancelBtn = nullptr;
    QPushButton* m_saveFicBtn = nullptr;
    QPushButton* m_openFicBtn = nullptr;
    QPushButton* m_saveImgBtn = nullptr;

    fic::GrayImage m_sourceGray;
    fic::CompressedImage m_compressed;
    QImage m_originalImage;
    QImage m_reconstructedImage;

    std::atomic<bool> m_cancelRequested{false};
    std::thread m_worker;
};
