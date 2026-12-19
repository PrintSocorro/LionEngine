#pragma once

#include "lion/desktop/generation_adapter.hpp"

#include <mutex>
#include <stop_token>
#include <thread>

namespace lion::desktop {

// Explicitly simulated implementation used until LE-004-A is integrated.
// It never claims to run inference or validate a real GGUF payload.
class SimulatedGenerationAdapter final : public GenerationAdapter {
public:
    ~SimulatedGenerationAdapter() override;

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
    mutable std::mutex mutex_;
    AdapterState state_ = AdapterState::idle;
    std::jthread model_worker_;
    std::jthread generation_worker_;
    std::stop_source stop_source_;
};

} // namespace lion::desktop
