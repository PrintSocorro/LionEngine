#include "lion/desktop/simulated_generation_adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace lion::desktop {
namespace {

using namespace std::chrono_literals;

bool hasGgufExtension(const std::filesystem::path& path)
{
    auto extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    return extension == ".gguf";
}

} // namespace

SimulatedGenerationAdapter::~SimulatedGenerationAdapter()
{
    requestStop();
    if (model_worker_.joinable()) {
        model_worker_.join();
    }
    if (generation_worker_.joinable()) {
        generation_worker_.join();
    }
}

bool SimulatedGenerationAdapter::isSimulation() const noexcept
{
    return true;
}

AdapterState SimulatedGenerationAdapter::state() const noexcept
{
    std::lock_guard lock(mutex_);
    return state_;
}

void SimulatedGenerationAdapter::loadModel(const std::filesystem::path& path,
                                           LoadCallback callback)
{
    if (model_worker_.joinable()) {
        model_worker_.join();
    }

    {
        std::lock_guard lock(mutex_);
        if (state_ == AdapterState::generating) {
            const ModelLoadResult result{
                false,
                "Aguarde a geração atual terminar antes de carregar outro modelo.",
                0.0};
            if (callback) {
                callback(result);
            }
            return;
        }
        state_ = AdapterState::loading;
    }

    model_worker_ = std::jthread([this, path, callback = std::move(callback)] {
        std::this_thread::sleep_for(180ms);

        ModelLoadResult result;
        if (path.empty()) {
            result.message = "Selecione um arquivo GGUF local.";
        } else if (!hasGgufExtension(path)) {
            result.message = "Carga simulada recusada: a extensão deve ser .gguf.";
        } else if (!std::filesystem::exists(path) ||
                   !std::filesystem::is_regular_file(path)) {
            result.message = "Carga simulada falhou: o arquivo GGUF não existe.";
        } else if (std::filesystem::file_size(path) == 0U) {
            result.message = "Carga simulada falhou: o arquivo GGUF está vazio.";
        } else {
            result.success = true;
            result.load_ms = 180.0;
            result.message =
                "Modelo simulado carregado. A validação GGUF real fica com o runtime.";
        }

        {
            std::lock_guard lock(mutex_);
            state_ = result.success ? AdapterState::ready : AdapterState::error;
        }
        if (callback) {
            callback(result);
        }
    });
}

void SimulatedGenerationAdapter::unloadModel()
{
    requestStop();
    if (generation_worker_.joinable()) {
        generation_worker_.join();
    }
    if (model_worker_.joinable()) {
        model_worker_.join();
    }

    std::lock_guard lock(mutex_);
    state_ = AdapterState::idle;
}

bool SimulatedGenerationAdapter::beginGeneration(
    const GenerationRequest& request,
    TokenCallback on_token,
    TelemetryCallback on_telemetry,
    FinishedCallback on_finished)
{
    if (generation_worker_.joinable()) {
        generation_worker_.join();
    }

    {
        std::lock_guard lock(mutex_);
        if (state_ != AdapterState::ready) {
            return false;
        }
        state_ = AdapterState::generating;
        stop_source_ = std::stop_source{};
    }

    const auto stop_token = stop_source_.get_token();
    generation_worker_ = std::jthread(
        [this,
         request,
         stop_token,
         on_token = std::move(on_token),
         on_telemetry = std::move(on_telemetry),
         on_finished = std::move(on_finished)] {
            const auto started_at = std::chrono::steady_clock::now();
            double ttft_ms = 0.0;
            std::size_t generated_tokens = 0;
            bool cancelled = false;
            bool failed = false;
            std::string error_message;

            const std::vector<std::string> chunks = {
                "Resposta simulada. ",
                "O runtime real sera conectado ",
                "sem bloquear a interface."};

            try {
                std::this_thread::sleep_for(90ms);
                if (stop_token.stop_requested()) {
                    cancelled = true;
                }

                for (const auto& chunk : chunks) {
                    if (cancelled || stop_token.stop_requested()) {
                        cancelled = true;
                        break;
                    }
                    if (generated_tokens >= request.max_tokens) {
                        break;
                    }

                    if (generated_tokens == 0U) {
                        ttft_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - started_at)
                                      .count();
                    }
                    if (on_token) {
                        on_token(chunk);
                    }
                    ++generated_tokens;
                    std::this_thread::sleep_for(35ms);
                }
            } catch (const std::exception& error) {
                failed = true;
                error_message = error.what();
            }

            const auto finished_at = std::chrono::steady_clock::now();
            const double generation_ms =
                std::chrono::duration<double, std::milli>(finished_at - started_at)
                    .count();
            const double decode_ms =
                generation_ms > ttft_ms ? generation_ms - ttft_ms : 0.0;

            Telemetry telemetry;
            telemetry.prompt_tokens = request.prompt.size() / 4U + 1U;
            telemetry.generated_tokens = generated_tokens;
            telemetry.ttft_ms = ttft_ms;
            telemetry.prefill_ms = ttft_ms;
            telemetry.decode_ms = decode_ms;
            telemetry.generation_ms = generation_ms;
            telemetry.prefill_tokens_per_second =
                ttft_ms > 0.0
                    ? static_cast<double>(telemetry.prompt_tokens) * 1000.0 / ttft_ms
                    : 0.0;
            telemetry.decode_tokens_per_second =
                decode_ms > 0.0
                    ? static_cast<double>(generated_tokens) * 1000.0 / decode_ms
                    : 0.0;
            telemetry.ram_used_mb = 128.0;
            telemetry.vram_used_mb = 0.0;

            if (on_telemetry) {
                on_telemetry(telemetry);
            }

            GenerationResult result;
            result.telemetry = telemetry;
            if (failed) {
                result.reason = FinishReason::failed;
                result.message = error_message;
            } else if (cancelled) {
                result.reason = FinishReason::cancelled;
                result.message = "Geração simulada cancelada.";
            } else {
                result.reason = FinishReason::end_of_sequence;
                result.message = "Geração simulada concluída.";
            }

            {
                std::lock_guard lock(mutex_);
                state_ = AdapterState::ready;
            }
            if (on_finished) {
                on_finished(result);
            }
        });

    return true;
}

void SimulatedGenerationAdapter::requestStop()
{
    stop_source_.request_stop();
}

void SimulatedGenerationAdapter::clearSession()
{
    // The simulated adapter has no KV cache. The runtime implementation will
    // map this call to GenerationSession::reset().
}

} // namespace lion::desktop
