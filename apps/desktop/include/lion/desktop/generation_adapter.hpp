#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace lion::desktop {

enum class AdapterState {
    idle,
    loading,
    ready,
    generating,
    error,
};

enum class FinishReason {
    end_of_sequence,
    length,
    cancelled,
    failed,
};

struct Telemetry {
    std::size_t prompt_tokens = 0;
    std::size_t generated_tokens = 0;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double generation_ms = 0.0;
    double prefill_tokens_per_second = 0.0;
    double decode_tokens_per_second = 0.0;
    double ram_used_mb = 0.0;
    double vram_used_mb = 0.0;
};

struct ModelLoadResult {
    bool success = false;
    std::string message;
    double load_ms = 0.0;
};

struct GenerationRequest {
    std::string prompt;
    std::size_t max_tokens = 128;
    double temperature = 0.0;
    double top_p = 1.0;
    std::uint64_t seed = 42;
};

struct GenerationResult {
    FinishReason reason = FinishReason::failed;
    std::string message;
    Telemetry telemetry;
};

using LoadCallback = std::function<void(const ModelLoadResult&)>;
using TokenCallback = std::function<void(std::string_view)>;
using TelemetryCallback = std::function<void(const Telemetry&)>;
using FinishedCallback = std::function<void(const GenerationResult&)>;

// Contract owned by the desktop layer. Implementations may call callbacks from
// a worker thread, so callbacks must return quickly and the controller is
// responsible for delivering state changes to the QML thread.
class GenerationAdapter {
public:
    virtual ~GenerationAdapter() = default;

    [[nodiscard]] virtual bool isSimulation() const noexcept = 0;
    [[nodiscard]] virtual AdapterState state() const noexcept = 0;

    virtual void loadModel(const std::filesystem::path& path,
                           LoadCallback callback) = 0;
    virtual void unloadModel() = 0;

    virtual bool beginGeneration(const GenerationRequest& request,
                                 TokenCallback on_token,
                                 TelemetryCallback on_telemetry,
                                 FinishedCallback on_finished) = 0;
    virtual void requestStop() = 0;
    virtual void clearSession() = 0;
};

} // namespace lion::desktop
