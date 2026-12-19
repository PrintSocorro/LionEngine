#pragma once

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace lion::desktop::detail {

// Keep the user-token policy aligned with server/api.cpp; no HTTP dependency.
inline std::string buildChatPrompt(std::string_view user_message)
{
    constexpr std::array<std::string_view, 26> reserved = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
        "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
        "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
        "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>", "<think>", "</think>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>",
    };
    for (const auto token : reserved) {
        if (user_message.find(token) != std::string_view::npos) {
            throw std::invalid_argument("A mensagem contem um marcador de controle reservado.");
        }
    }
    std::string prompt = "<|im_start|>user\n";
    prompt.append(user_message);
    prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    return prompt;
}

} // namespace lion::desktop::detail
