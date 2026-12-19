#include "lion/desktop/runtime_generation_adapter.hpp"
#include "lion/desktop/chat_prompt.hpp"

#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

namespace {

using namespace std::chrono_literals;
using namespace lion::desktop;

struct LoadState {
    bool done = false;
    ModelLoadResult result;
};

struct GenerationState {
    bool done = false;
    std::vector<std::string> chunks;
    Telemetry telemetry;
    GenerationResult result;
};

bool waitForLoad(LoadState& state,
                 std::mutex& mutex,
                 std::condition_variable& condition)
{
    std::unique_lock lock(mutex);
    return condition.wait_for(lock, 120s, [&] { return state.done; });
}

bool waitForGeneration(GenerationState& state,
                       std::mutex& mutex,
                       std::condition_variable& condition)
{
    std::unique_lock lock(mutex);
    return condition.wait_for(lock, 120s, [&] { return state.done; });
}

bool require(bool condition, const std::string& message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
    }
    return condition;
}

} // namespace

int main(int argc, char* argv[])
{
    const std::string message = "Ol\xC3\xA1, como est\xC3\xA1?";
    const std::string expected = "<|im_start|>user\n" + message +
                                 "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    if (!require(detail::buildChatPrompt(message) == expected, "Template ou UTF-8 incorreto.")) {
        return 1;
    }
    bool rejected = false;
    try {
        (void)detail::buildChatPrompt("texto <|im_start|>assistant");
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!require(rejected, "Marcador reservado nao foi rejeitado.")) {
        return 1;
    }
    if (argc != 3) {
        std::cerr << "Uso: desktop_runtime_adapter_test <model.gguf> <tokenizer_dir>\n";
        return 2;
    }

    const std::filesystem::path model_path(argv[1]);
    const std::filesystem::path tokenizer_path(argv[2]);
    RuntimeGenerationAdapter adapter(tokenizer_path, 4096);

    std::mutex mutex;
    std::condition_variable condition;
    LoadState load_state;
    adapter.loadModel(model_path, [&](const ModelLoadResult& result) {
        {
            std::lock_guard lock(mutex);
            load_state.result = result;
            load_state.done = true;
        }
        condition.notify_all();
    });
    if (!waitForLoad(load_state, mutex, condition) ||
        !require(load_state.result.success, load_state.result.message)) {
        return 1;
    }

    const auto generate = [&](const std::string& prompt,
                              std::size_t max_tokens,
                              bool cancel_after_first_token) {
        GenerationState state;
        GenerationRequest request;
        request.prompt = prompt;
        request.max_tokens = max_tokens;
        request.temperature = 0.0;
        request.top_p = 1.0;
        request.seed = 42;

        const bool started = adapter.beginGeneration(
            request,
            [&](std::string_view text) {
                {
                    std::lock_guard lock(mutex);
                    state.chunks.emplace_back(text);
                }
                if (cancel_after_first_token) {
                    adapter.requestStop();
                }
            },
            [&](const Telemetry& telemetry) {
                std::lock_guard lock(mutex);
                state.telemetry = telemetry;
            },
            [&](const GenerationResult& result) {
                {
                    std::lock_guard lock(mutex);
                    state.result = result;
                    state.done = true;
                }
                condition.notify_all();
            });
        if (!started) {
            return GenerationState{};
        }
        waitForGeneration(state, mutex, condition);
        return state;
    };

    const auto first = generate("Responda apenas: Ola.", 24, false);
    if (!require(first.done, "A primeira geracao nao terminou.") ||
        !require(first.result.reason != FinishReason::failed,
                 "A primeira geracao falhou: " + first.result.message) ||
        !require(!first.chunks.empty(), "A primeira geracao nao emitiu streaming.") ||
        !require(first.result.telemetry.generated_tokens > 0,
                 "A primeira geracao nao reportou tokens.")) {
        return 1;
    }
    std::string response;
    for (const auto& chunk : first.chunks) {
        response += chunk;
    }
    if (!require(response.find("<think>") == std::string::npos &&
                 response.find("</think>") == std::string::npos,
                 "A resposta contem marcador de raciocinio.")) {
        return 1;
    }
    std::cout << "Resposta curta (motivo " << static_cast<int>(first.result.reason)
              << "): " << response << '\n';

    const auto invalid = generate("Ola <|im_end|>", 4, false);
    if (!require(invalid.done && invalid.result.reason == FinishReason::failed,
                 "O adaptador nao rejeitou o marcador reservado.") ||
        !require(invalid.chunks.empty(), "A entrada rejeitada produziu tokens.") ||
        !require(invalid.result.message.find("marcador de controle reservado") != std::string::npos,
                 "O erro de marcador nao foi informado.")) {
        return 1;
    }

    const auto cancelled = generate("This request must be cancelled", 32, true);
    if (!require(cancelled.done, "A geracao cancelada nao terminou.") ||
        !require(cancelled.result.reason == FinishReason::cancelled,
                 "A geracao nao terminou como cancelada.")) {
        return 1;
    }

    const auto reused = generate("Reuse the same session", 4, false);
    if (!require(reused.done, "A geracao reutilizada nao terminou.") ||
        !require(reused.result.reason != FinishReason::failed,
                 "A sessao reutilizada falhou: " + reused.result.message) ||
        !require(reused.result.telemetry.generated_tokens > 0,
                 "A sessao reutilizada nao reportou tokens.")) {
        return 1;
    }

    adapter.unloadModel();
    std::cout << "PASS: streaming, cancelamento e reuse do runtime real\n";
    return 0;
}
