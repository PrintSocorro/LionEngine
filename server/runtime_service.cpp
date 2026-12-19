#include "lion/server/runtime_service.hpp"

#include <lion/generation.hpp>

#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <utility>

namespace lion::server {
namespace {

GenerationResult map_result(const lion::runtime::GenerationResult& runtime_result) {
    GenerationResult result;
    switch (runtime_result.reason) {
    case lion::runtime::FinishReason::length: result.reason = FinishReason::length; break;
    case lion::runtime::FinishReason::eos: result.reason = FinishReason::eos; break;
    case lion::runtime::FinishReason::cancelled: result.reason = FinishReason::cancelled; break;
    }
    result.prompt_tokens = runtime_result.prompt_tokens;
    result.generated_tokens = runtime_result.generated_tokens;
    result.decoded_tokens = runtime_result.decoded_tokens;
    result.ttft_ms = runtime_result.ttft_ms;
    result.prefill_ms = runtime_result.prefill_ms;
    result.decode_ms = runtime_result.decode_ms;
    result.generation_ms = runtime_result.generation_ms;
    result.incomplete_bytes = runtime_result.incomplete_bytes;
    return result;
}

class RuntimeGenerationService final : public GenerationService {
public:
    explicit RuntimeGenerationService(const RuntimeServiceConfig& config) : config_(config) {
        std::promise<void> startup;
        auto startup_result = startup.get_future();
        worker_ = std::thread([this, startup = std::move(startup)]() mutable {
            run_worker(std::move(startup));
        });
        try {
            startup_result.get();
        } catch (...) {
            stop_worker();
            throw;
        }
    }

    ~RuntimeGenerationService() override { stop_worker(); }

    RuntimeGenerationService(const RuntimeGenerationService&) = delete;
    RuntimeGenerationService& operator=(const RuntimeGenerationService&) = delete;

    GenerationResult generate(const GenerationRequest& request, std::stop_token stop,
                              const GenerationCallback& on_token) override {
        auto job = std::make_shared<Job>();
        job->request = request;
        job->on_token = on_token;
        auto result = job->completion.get_future();

        std::stop_callback cancel_callback(stop, [job] { job->stop_source.request_stop(); });
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_) {
                throw std::runtime_error("The runtime generation service is stopping");
            }
            queue_.push_back(job);
        }
        queue_ready_.notify_one();
        return result.get();
    }

private:
    struct Job {
        GenerationRequest request;
        GenerationCallback on_token;
        std::stop_source stop_source;
        std::promise<GenerationResult> completion;
    };

    void run_worker(std::promise<void> startup) {
        std::unique_ptr<lion::runtime::GenerationSession> session;
        try {
            session = std::make_unique<lion::runtime::GenerationSession>(
                config_.model_path, config_.tokenizer_dir, config_.context);
            startup.set_value();
        } catch (...) {
            startup.set_exception(std::current_exception());
            return;
        }

        while (true) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lock(queue_mutex_);
                queue_ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stopping_) break;
                    continue;
                }
                job = std::move(queue_.front());
                queue_.pop_front();
                active_job_ = job;
            }

            complete_job(*job, *session);

            {
                std::lock_guard lock(queue_mutex_);
                active_job_.reset();
            }
        }
    }

    void complete_job(Job& job, lion::runtime::GenerationSession& session) {
        try {
            if (job.stop_source.stop_requested()) {
                GenerationResult cancelled;
                cancelled.reason = FinishReason::cancelled;
                job.completion.set_value(std::move(cancelled));
                return;
            }

            lion::runtime::GenerationOptions options;
            options.max_tokens = job.request.max_tokens;
            options.sampling = {static_cast<float>(job.request.temperature),
                                static_cast<float>(job.request.top_p), job.request.seed};

            const auto runtime_result = session.generate(
                job.request.prompt, options,
                [&](const lion::runtime::TokenEvent& event) {
                    job.on_token(GenerationToken{static_cast<std::uint64_t>(event.id), event.text});
                },
                job.stop_source.get_token());
            job.completion.set_value(map_result(runtime_result));
        } catch (...) {
            job.completion.set_exception(std::current_exception());
        }
    }

    void stop_worker() {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
            if (active_job_) active_job_->stop_source.request_stop();
            for (const auto& job : queue_) job->stop_source.request_stop();
        }
        queue_ready_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    RuntimeServiceConfig config_;
    std::mutex queue_mutex_;
    std::condition_variable queue_ready_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::shared_ptr<Job> active_job_;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace

std::unique_ptr<GenerationService>
make_runtime_service(const RuntimeServiceConfig& config) {
    if (config.model_path.empty() || config.tokenizer_dir.empty()) {
        throw std::invalid_argument("Model path and tokenizer directory are required");
    }
    if (config.context == 0 || config.context > 4096) {
        throw std::invalid_argument("Context must be in [1, 4096]");
    }
    return std::make_unique<RuntimeGenerationService>(config);
}

} // namespace lion::server
