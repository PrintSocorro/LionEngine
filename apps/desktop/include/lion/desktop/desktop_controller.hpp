#pragma once

#include "lion/desktop/generation_adapter.hpp"

#include <QObject>
#include <QMetaObject>
#include <QThread>
#include <QUrl>
#include <QVariantList>
#include <QVariantMap>
#include <QtQml/qqmlregistration.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

namespace lion::desktop {

class DesktopController : public QObject {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(bool simulation READ simulation CONSTANT)
    Q_PROPERTY(QString modelState READ modelState NOTIFY modelStateChanged)
    Q_PROPERTY(QString modelPath READ modelPath NOTIFY modelChanged)
    Q_PROPERTY(QString statusMessage READ statusMessage NOTIFY statusMessageChanged)
    Q_PROPERTY(QString errorMessage READ errorMessage NOTIFY errorMessageChanged)
    Q_PROPERTY(bool generating READ generating NOTIFY generatingChanged)
    Q_PROPERTY(bool canSend READ canSend NOTIFY requestStateChanged)
    Q_PROPERTY(QVariantList messages READ messages NOTIFY messagesChanged)
    Q_PROPERTY(QVariantMap telemetry READ telemetry NOTIFY telemetryChanged)

public:
    explicit DesktopController(QObject* parent = nullptr);
    DesktopController(std::shared_ptr<GenerationAdapter> adapter,
                      QObject* parent = nullptr);
    ~DesktopController() override = default;

    [[nodiscard]] bool simulation() const noexcept;
    [[nodiscard]] QString modelState() const noexcept;
    [[nodiscard]] QString modelPath() const noexcept;
    [[nodiscard]] QString statusMessage() const noexcept;
    [[nodiscard]] QString errorMessage() const noexcept;
    [[nodiscard]] bool generating() const noexcept;
    [[nodiscard]] bool canSend() const noexcept;
    [[nodiscard]] QVariantList messages() const noexcept;
    [[nodiscard]] QVariantMap telemetry() const noexcept;

    Q_INVOKABLE void loadModel(const QUrl& fileUrl);
    Q_INVOKABLE void unloadModel();
    Q_INVOKABLE void sendPrompt(const QString& prompt);
    Q_INVOKABLE void stopGeneration();
    Q_INVOKABLE void clearSession();

signals:
    void modelStateChanged();
    void modelChanged();
    void statusMessageChanged();
    void errorMessageChanged();
    void generatingChanged();
    void requestStateChanged();
    void messagesChanged();
    void telemetryChanged();

private:
    template <typename Function>
    void dispatchToUi(Function&& function)
    {
        if (QThread::currentThread() == thread()) {
            std::invoke(std::forward<Function>(function));
            return;
        }

        auto queued = [function = std::forward<Function>(function)]() mutable {
            std::invoke(function);
        };
        QMetaObject::invokeMethod(this, queued, Qt::QueuedConnection);
    }

    void setModelState(const QString& state);
    void setStatusMessage(const QString& message);
    void setErrorMessage(const QString& message);
    void setGenerating(bool value);
    void setTelemetry(const Telemetry& value);
    void appendAssistantText(const QString& text);
    void finishGeneration(std::uint64_t epoch,
                          const GenerationResult& result);

    std::shared_ptr<GenerationAdapter> adapter_;
    QString model_state_ = QStringLiteral("Nenhum modelo");
    QString model_path_;
    QString status_message_ = QStringLiteral("Selecione um GGUF local.");
    QString error_message_;
    QVariantList messages_;
    QVariantMap telemetry_;
    bool generating_ = false;
    std::uint64_t model_epoch_ = 0;
    std::uint64_t generation_epoch_ = 0;
    int assistant_message_index_ = -1;
};

} // namespace lion::desktop
