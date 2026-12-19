#include "lion/desktop/runtime_generation_adapter.hpp"
#include "lion/desktop/chat_prompt.hpp"

#include <memory>
#include <utility>

namespace lion::desktop {

RuntimeGenerationAdapter::RuntimeGenerationAdapter(
    std::filesystem::path tokenizer_directory,
    std::size_t context,
    qwen3::OutputBackend backend)
    : tokenizer_directory_(std::move(tokenizer_directory)),
      context_(context),
      backend_(backend),
      worker_([this] { workerLoop(); })
{
}

RuntimeGenerationAdapter::~RuntimeGenerationAdapter()
{
    requestStop();
    {
        std::lock_guard lock(queue_mutex_);
        shutdown_requested_ = true;
    }
    queue_condition_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

bool RuntimeGenerationAdapter::isSimulation() const noexcept
{
    return false;
}

AdapterState RuntimeGenerationAdapter::state() const noexcept
{
    std::lock_guard lock(state_mutex_);
    return state_;
}

void RuntimeGenerationAdapter::loadModel(const std::filesystem::path& path,
                                         LoadCallback callback)
{
    {
        std::lock_guard lock(state_mutex_);
        if (state_ == AdapterState::generating) {
            if (callback) {
                callback(ModelLoadResult{
                    false,
                    "Aguarde a geração atual terminar antes de carregar outro modelo.",
                    0.0});
            }
            return;
        }
        state_ = AdapterState::loading;
    }

    Command command;
    command.type = CommandType::load;
    command.path = path;
    command.on_load = std::move(callback);
    enqueue(std::move(command));
}

void RuntimeGenerationAdapter::unloadModel()
{
    requestStop();
    {
        std::lock_guard lock(state_mutex_);
        state_ = AdapterState::idle;
    }

    Command command;
    command.type = CommandType::unload;
    enqueue(std::move(command));
}

bool RuntimeGenerationAdapter::beginGeneration(
    const GenerationRequest& request,
    TokenCallback on_token,
    TelemetryCallback on_telemetry,
    FinishedCallback on_finished)
{
    std::stop_source stop_source;
    {
        std::lock_guard lock(state_mutex_);
        if (state_ != AdapterState::ready) {
            return false;
        }
        state_ = AdapterState::generating;
    }

    {
        std::lock_guard lock(request_mutex_);
        pending_request_ = stop_source;
    }

    Command command;
    command.type = CommandType::generate;
    command.request = request;
    command.on_token = std::move(on_token);
    command.on_telemetry = std::move(on_telemetry);
    command.on_finished = std::move(on_finished);
    command.stop_source = stop_source;
    enqueue(std::move(command));
    return true;
}

void RuntimeGenerationAdapter::requestStop()
{
    std::optional<std::stop_source> pending;
    std::optional<std::stop_source> active;
    {
        std::lock_guard lock(request_mutex_);
        pending = pending_request_;
        active = active_request_;
    }
    if (pending) {
        pending->request_stop();
    }
    if (active) {
        active->request_stop();
    }
}

void RuntimeGenerationAdapter::clearSession()
{
    requestStop();
    Command command;
    command.type = CommandType::clear;
    enqueue(std::move(command));
}

void RuntimeGenerationAdapter::enqueue(Command command)
{
    {
        std::lock_guard lock(queue_mutex_);
        if (shutdown_requested_) {
            return;
        }
        commands_.push_back(std::move(command));
    }
    queue_condition_.notify_one();
}

void RuntimeGenerationAdapter::workerLoop()
{
    std::unique_ptr<runtime::GenerationSession> session;

    while (true) {
        Command command;
        {
            std::unique_lock lock(queue_mutex_);
            queue_condition_.wait(lock, [this] {
                return shutdown_requested_ || !commands_.empty();
            });
            if (shutdown_requested_) {
                return;
            }
            command = std::move(commands_.front());
            commands_.pop_front();
        }

        switch (command.type) {
        case CommandType::load:
            handleLoad(command, session);
            break;
        case CommandType::generate:
            handleGeneration(command, session);
            break;
        case CommandType::clear:
            handleClear(command, session);
            break;
        case CommandType::unload:
            handleUnload(command, session);
            break;
        }
    }
}

void RuntimeGenerationAdapter::handleLoad(
    Command& command,
    std::unique_ptr<runtime::GenerationSession>& session)
{
    ModelLoadResult result;
    try {
        session.reset();
        if (tokenizer_directory_.empty()) {
            throw std::runtime_error(
                "O diretorio do tokenizer Qwen3 nao foi configurado.");
        }
        session = std::make_unique<runtime::GenerationSession>(
            command.path, tokenizer_directory_, context_, backend_);
        result.success = true;
        result.load_ms = session->load_ms();
        result.message = "Modelo real carregado pelo runtime LE-004-A.";
    } catch (const std::exception& error) {
        session.reset();
        result.success = false;
        result.message = std::string("Falha ao carregar o modelo: ") + error.what();
    } catch (...) {
        session.reset();
        result.success = false;
        result.message = "Falha desconhecida ao carregar o modelo.";
    }

    {
        std::lock_guard lock(state_mutex_);
        state_ = result.success ? AdapterState::ready : AdapterState::error;
    }
    if (command.on_load) {
        command.on_load(result);
    }
}

void RuntimeGenerationAdapter::handleGeneration(
    Command& command,
    std::unique_ptr<runtime::GenerationSession>& session)
{
    if (!session) {
        const GenerationResult result{
            FinishReason::failed,
            "Nenhum modelo real carregado.",
            Telemetry{}};
        {
            std::lock_guard lock(state_mutex_);
            state_ = AdapterState::error;
        }
        if (command.on_finished) {
            command.on_finished(result);
        }
        return;
    }

    {
        std::lock_guard lock(request_mutex_);
        active_request_ = command.stop_source;
        pending_request_.reset();
    }

    runtime::GenerationOptions options;
    options.max_tokens = command.request.max_tokens;
    options.sampling = {static_cast<float>(command.request.temperature),
                        static_cast<float>(command.request.top_p),
                        static_cast<std::uint64_t>(command.request.seed)};

    GenerationResult desktop_result;
    try {
        const auto runtime_result = session->generate(
            detail::buildChatPrompt(command.request.prompt),
            options,
            [&command](const runtime::TokenEvent& event) {
                if (command.on_token) {
                    command.on_token(event.text);
                }
            },
            command.stop_source.get_token());

        Telemetry telemetry;
        telemetry.prompt_tokens = runtime_result.prompt_tokens;
        telemetry.generated_tokens = runtime_result.generated_tokens;
        telemetry.ttft_ms = runtime_result.ttft_ms.value_or(0.0);
        telemetry.prefill_ms = runtime_result.prefill_ms;
        telemetry.decode_ms = runtime_result.decode_ms;
        telemetry.generation_ms = runtime_result.generation_ms;
        telemetry.prefill_tokens_per_second =
            runtime_result.prefill_ms > 0.0
                ? static_cast<double>(runtime_result.prompt_tokens) * 1000.0 /
                      runtime_result.prefill_ms
                : 0.0;
        telemetry.decode_tokens_per_second =
            runtime_result.decode_ms > 0.0
                ? static_cast<double>(runtime_result.decoded_tokens) * 1000.0 /
                      runtime_result.decode_ms
                : 0.0;

        desktop_result.telemetry = telemetry;
        switch (runtime_result.reason) {
        case runtime::FinishReason::length:
            desktop_result.reason = FinishReason::length;
            desktop_result.message = "Geracao encerrada pelo limite de tokens.";
            break;
        case runtime::FinishReason::eos:
            desktop_result.reason = FinishReason::end_of_sequence;
            desktop_result.message = "Geracao real concluida.";
            break;
        case runtime::FinishReason::cancelled:
            desktop_result.reason = FinishReason::cancelled;
            desktop_result.message = "Geracao real cancelada.";
            break;
        }
    } catch (const std::exception& error) {
        desktop_result.reason = FinishReason::failed;
        desktop_result.message = std::string("Falha na geracao: ") + error.what();
    } catch (...) {
        desktop_result.reason = FinishReason::failed;
        desktop_result.message = "Falha desconhecida na geracao.";
    }

    {
        std::lock_guard lock(request_mutex_);
        active_request_.reset();
    }
    {
        std::lock_guard lock(state_mutex_);
        state_ = AdapterState::ready;
    }
    if (command.on_telemetry) {
        command.on_telemetry(desktop_result.telemetry);
    }
    if (command.on_finished) {
        command.on_finished(desktop_result);
    }
}

void RuntimeGenerationAdapter::handleClear(
    Command& command,
    std::unique_ptr<runtime::GenerationSession>& session)
{
    (void)command;
    try {
        if (session) {
            session->reset();
        }
    } catch (const std::exception& error) {
        {
            std::lock_guard lock(state_mutex_);
            state_ = AdapterState::error;
        }
        GenerationResult result;
        result.reason = FinishReason::failed;
        result.message = std::string("Falha ao limpar a sessao: ") + error.what();
        if (command.on_finished) {
            command.on_finished(result);
        }
    }
}

void RuntimeGenerationAdapter::handleUnload(
    Command& command,
    std::unique_ptr<runtime::GenerationSession>& session)
{
    (void)command;
    session.reset();
    std::lock_guard lock(state_mutex_);
    state_ = AdapterState::idle;
}

} // namespace lion::desktop
