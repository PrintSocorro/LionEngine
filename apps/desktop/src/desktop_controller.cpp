#include "lion/desktop/desktop_controller.hpp"

#include "lion/desktop/simulated_generation_adapter.hpp"

#if defined(LION_DESKTOP_HAS_RUNTIME)
#include "lion/desktop/runtime_generation_adapter.hpp"
#include <QByteArray>
#endif

#include <QVariantMap>

#include <exception>
#include <utility>

namespace lion::desktop {
namespace {

std::shared_ptr<GenerationAdapter> makeDefaultAdapter()
{
#if defined(LION_DESKTOP_HAS_RUNTIME)
    const QByteArray mode = qgetenv("LION_DESKTOP_MODE");
    if (mode == "runtime") {
        const QString tokenizer = qEnvironmentVariable("LION_TOKENIZER_DIR");
        const QByteArray backend_name = qgetenv("LION_DESKTOP_BACKEND");
        const auto backend = backend_name == "cuda"
                                 ? qwen3::OutputBackend::cuda
                                 : qwen3::OutputBackend::cpu;
        return std::make_shared<RuntimeGenerationAdapter>(
            std::filesystem::path(tokenizer.toStdWString()),
            4096,
            backend);
    }
#endif
    return std::make_shared<SimulatedGenerationAdapter>();
}

} // namespace

DesktopController::DesktopController(QObject* parent)
    : DesktopController(makeDefaultAdapter(), parent)
{
}

DesktopController::DesktopController(std::shared_ptr<GenerationAdapter> adapter,
                                   QObject* parent)
    : QObject(parent),
      adapter_(std::move(adapter))
{
}

bool DesktopController::simulation() const noexcept
{
    return adapter_->isSimulation();
}

QString DesktopController::modelState() const noexcept
{
    return model_state_;
}

QString DesktopController::modelPath() const noexcept
{
    return model_path_;
}

QString DesktopController::statusMessage() const noexcept
{
    return status_message_;
}

QString DesktopController::errorMessage() const noexcept
{
    return error_message_;
}

bool DesktopController::generating() const noexcept
{
    return generating_;
}

bool DesktopController::canSend() const noexcept
{
    return model_state_ == QStringLiteral("Pronto") && !generating_;
}

QVariantList DesktopController::messages() const noexcept
{
    return messages_;
}

QVariantMap DesktopController::telemetry() const noexcept
{
    return telemetry_;
}

void DesktopController::loadModel(const QUrl& fileUrl)
{
    if (generating_) {
        setErrorMessage(QStringLiteral("Pare a geração atual antes de trocar o modelo."));
        return;
    }

    const QString local_path = fileUrl.toLocalFile();
    model_path_ = local_path;
    emit modelChanged();

    ++model_epoch_;
    const auto epoch = model_epoch_;
    setErrorMessage(QString());
    setModelState(QStringLiteral("Carregando"));
    setStatusMessage(adapter_->isSimulation()
                         ? QStringLiteral("Carregando GGUF simulado...")
                         : QStringLiteral("Carregando GGUF real..."));

    adapter_->loadModel(std::filesystem::path(local_path.toStdWString()),
                        [this, epoch](const ModelLoadResult& result) {
                            dispatchToUi([this, epoch, result] {
                                if (epoch != model_epoch_) {
                                    return;
                                }
                                if (result.success) {
                                    setModelState(QStringLiteral("Pronto"));
                                    setStatusMessage(QString::fromStdString(
                                        result.message));
                                } else {
                                    setModelState(QStringLiteral("Erro"));
                                    setErrorMessage(QString::fromStdString(
                                        result.message));
                                    setStatusMessage(
                                        QStringLiteral("A carga do modelo não terminou."));
                                }
                                emit requestStateChanged();
                            });
                        });
}

void DesktopController::unloadModel()
{
    ++model_epoch_;
    ++generation_epoch_;
    adapter_->requestStop();
    adapter_->unloadModel();
    setGenerating(false);
    setModelState(QStringLiteral("Nenhum modelo"));
    setStatusMessage(QStringLiteral("Modelo descarregado."));
    setErrorMessage(QString());
    emit requestStateChanged();
}

void DesktopController::sendPrompt(const QString& prompt)
{
    const QString trimmed_prompt = prompt.trimmed();
    if (trimmed_prompt.isEmpty()) {
        return;
    }
    if (!canSend()) {
        setErrorMessage(adapter_->isSimulation()
                            ? QStringLiteral("Carregue um GGUF simulado antes de enviar uma mensagem.")
                            : QStringLiteral("Carregue um GGUF real antes de enviar uma mensagem."));
        return;
    }

    QVariantMap user_message;
    user_message.insert(QStringLiteral("author"), QStringLiteral("user"));
    user_message.insert(QStringLiteral("body"), trimmed_prompt);
    user_message.insert(QStringLiteral("pending"), false);
    messages_.append(user_message);

    QVariantMap assistant_message;
    assistant_message.insert(QStringLiteral("author"), QStringLiteral("assistant"));
    assistant_message.insert(QStringLiteral("body"), QString());
    assistant_message.insert(QStringLiteral("pending"), true);
    messages_.append(assistant_message);
    assistant_message_index_ = messages_.size() - 1;

    emit messagesChanged();
    setErrorMessage(QString());
    setGenerating(true);
    setStatusMessage(adapter_->isSimulation()
                         ? QStringLiteral("Gerando resposta simulada...")
                         : QStringLiteral("Gerando resposta real..."));

    ++generation_epoch_;
    const auto epoch = generation_epoch_;
    GenerationRequest request;
    request.prompt = trimmed_prompt.toUtf8().toStdString();

    const auto on_token = [this, epoch](std::string_view text) {
        dispatchToUi([this, epoch, text = QString::fromUtf8(text.data(), text.size())] {
            if (epoch == generation_epoch_) {
                appendAssistantText(text);
            }
        });
    };
    const auto on_telemetry = [this, epoch](const Telemetry& telemetry) {
        dispatchToUi([this, epoch, telemetry] {
            if (epoch == generation_epoch_) {
                setTelemetry(telemetry);
            }
        });
    };
    const auto on_finished = [this, epoch](const GenerationResult& result) {
        dispatchToUi([this, epoch, result] {
            if (epoch == generation_epoch_) {
                finishGeneration(epoch, result);
            }
        });
    };

    try {
        if (!adapter_->beginGeneration(request, on_token, on_telemetry, on_finished)) {
            setGenerating(false);
            setModelState(QStringLiteral("Pronto"));
            setErrorMessage(
                QStringLiteral("O adaptador nao aceitou a solicitacao de geracao."));
            emit requestStateChanged();
        }
    } catch (const std::exception& error) {
        setGenerating(false);
        setModelState(QStringLiteral("Pronto"));
        setErrorMessage(QStringLiteral("Falha ao iniciar a geracao: %1")
                            .arg(QString::fromUtf8(error.what())));
        emit requestStateChanged();
    }
}

void DesktopController::stopGeneration()
{
    if (!generating_) {
        return;
    }
    setStatusMessage(adapter_->isSimulation()
                         ? QStringLiteral("Parando a geracao simulada...")
                         : QStringLiteral("Parando a geracao real..."));
    adapter_->requestStop();
}

void DesktopController::clearSession()
{
    ++generation_epoch_;
    adapter_->requestStop();
    adapter_->clearSession();
    setGenerating(false);
    messages_.clear();
    assistant_message_index_ = -1;
    telemetry_.clear();
    setErrorMessage(QString());
    setStatusMessage(QStringLiteral("Sessao limpa."));
    emit messagesChanged();
    emit telemetryChanged();
    emit requestStateChanged();
}

void DesktopController::setModelState(const QString& state)
{
    if (model_state_ == state) {
        return;
    }
    model_state_ = state;
    emit modelStateChanged();
    emit requestStateChanged();
}

void DesktopController::setStatusMessage(const QString& message)
{
    if (status_message_ == message) {
        return;
    }
    status_message_ = message;
    emit statusMessageChanged();
}

void DesktopController::setErrorMessage(const QString& message)
{
    if (error_message_ == message) {
        return;
    }
    error_message_ = message;
    emit errorMessageChanged();
}

void DesktopController::setGenerating(bool value)
{
    if (generating_ == value) {
        return;
    }
    generating_ = value;
    emit generatingChanged();
    emit requestStateChanged();
}

void DesktopController::setTelemetry(const Telemetry& value)
{
    telemetry_ = QVariantMap{
        {QStringLiteral("prompt_tokens"), static_cast<qulonglong>(value.prompt_tokens)},
        {QStringLiteral("generated_tokens"),
         static_cast<qulonglong>(value.generated_tokens)},
        {QStringLiteral("ttft_ms"), value.ttft_ms},
        {QStringLiteral("prefill_tps"), value.prefill_tokens_per_second},
        {QStringLiteral("decode_tps"), value.decode_tokens_per_second},
        {QStringLiteral("ram_mb"), value.ram_used_mb},
        {QStringLiteral("vram_mb"), value.vram_used_mb},
    };
    emit telemetryChanged();
}

void DesktopController::appendAssistantText(const QString& text)
{
    if (assistant_message_index_ < 0 ||
        assistant_message_index_ >= messages_.size()) {
        return;
    }

    QVariantMap message = messages_.at(assistant_message_index_).toMap();
    message.insert(QStringLiteral("body"),
                   message.value(QStringLiteral("body")).toString() + text);
    messages_[assistant_message_index_] = message;
    emit messagesChanged();
}

void DesktopController::finishGeneration(std::uint64_t epoch,
                                         const GenerationResult& result)
{
    Q_UNUSED(epoch)
    setGenerating(false);
    setTelemetry(result.telemetry);

    if (assistant_message_index_ >= 0 &&
        assistant_message_index_ < messages_.size()) {
        QVariantMap message = messages_.at(assistant_message_index_).toMap();
        message.insert(QStringLiteral("pending"), false);
        if (message.value(QStringLiteral("body")).toString().isEmpty()) {
            message.insert(
                QStringLiteral("body"),
                result.reason == FinishReason::cancelled
                    ? QStringLiteral("Geracao cancelada antes de produzir texto.")
                    : QStringLiteral("A geracao terminou sem texto."));
        }
        messages_[assistant_message_index_] = message;
        emit messagesChanged();
    }

    switch (result.reason) {
    case FinishReason::end_of_sequence:
    case FinishReason::length:
        setStatusMessage(QString::fromStdString(result.message));
        setErrorMessage(QString());
        break;
    case FinishReason::cancelled:
        setStatusMessage(QStringLiteral("Geracao cancelada."));
        setErrorMessage(QString());
        break;
    case FinishReason::failed:
        setStatusMessage(QStringLiteral("A geracao falhou."));
        setErrorMessage(QString::fromStdString(result.message));
        break;
    }
    emit requestStateChanged();
}

} // namespace lion::desktop
