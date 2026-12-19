#pragma once

#include "lion/desktop/generation_adapter.hpp"
#include "lion/generation.hpp"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <memory>
#include <stop_token>
#include <thread>

namespace lion::desktop {

// Adapter for LE-004-A. A dedicated worker owns GenerationSession for its
// whole lifetime, so model load, generation and reuse never touch the QML
// thread.
class RuntimeGenerationAdapter final : public GenerationAdapter {
public:
    RuntimeGenerationAdapter(std::filesystem::path tokenizer_directory,
                             std::size_t context = 4096,
                             qwen3::OutputBackend backend =
                                 qwen3::OutputBackend::cpu);
    ~RuntimeGenerationAdapter() override;

    [[nodiscard]] bool isSimulation() const noexcept override;
    [[nodiscard]] AdapterState state() const noexcept override;

    void loadModel(const std::filesystem::path& path,
                   LoadCallback callback) override;
    void unloadModel() override;

    bool beginGeneration(const GenerationRequest& request,
                         TokenCallback on_token,
                         TelemetryCallback on_telemetry,
                         FinishedCallback on_finished) override;
    void requestStop() override;
    void clearSession() override;

private:
    enum class CommandType {
        load,
        generate,
        clear,
        unload,
    };

    struct Command {
        CommandType type = CommandType::load;
        std::filesystem::path path;
        GenerationRequest request;
        LoadCallback on_load;
        TokenCallback on_token;
        TelemetryCallback on_telemetry;
        FinishedCallback on_finished;
        std::stop_source stop_source;
    };

    void workerLoop();
    void handleLoad(Command& command,
                    std::unique_ptr<runtime::GenerationSession>& session);
    void handleGeneration(Command& command,
                          std::unique_ptr<runtime::GenerationSession>& session);
    void handleClear(Command& command,
                     std::unique_ptr<runtime::GenerationSession>& session);
    void handleUnload(Command& command,
                      std::unique_ptr<runtime::GenerationSession>& session);
    void enqueue(Command command);

    const std::filesystem::path tokenizer_directory_;
    const std::size_t context_;
    const qwen3::OutputBackend backend_;

    mutable std::mutex state_mutex_;
    AdapterState state_ = AdapterState::idle;

    std::mutex queue_mutex_;
    std::condition_variable queue_condition_;
    std::deque<Command> commands_;
    bool shutdown_requested_ = false;
    std::jthread worker_;

    std::mutex request_mutex_;
    std::optional<std::stop_source> pending_request_;
    std::optional<std::stop_source> active_request_;
};

} // namespace lion::desktop
