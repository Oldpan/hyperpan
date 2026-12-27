// devdirs.h - where development builds and tests find the model files when no models root is given: the folder named
// by HYPERPAN_MODELS (a models root in the installed layout: qwen4-nvfp4\, dflash2\, w4\dense-nvfp4.safetensors, e.g. an
// installation's %LOCALAPPDATA%\Hyperpan\models), else this machine's old development folders. Standard library only,
// so CUDA test files can include it too.
#pragma once

#include <cstdlib>
#include <string>

namespace fp4::model {

// This machine's folders before 2026-12-11 (the model files now live in an installation; set HYPERPAN_MODELS). A
// release build (HYPERPAN_RELEASE, tools/release/build-release.ps1) has none and ignores HYPERPAN_MODELS: it always
// expects <exe dir>\..\models or --models.
#ifndef HYPERPAN_RELEASE
inline constexpr bool kDevFolders = true;
inline constexpr const char* kDevModelDir = "<models>/RadixArk-Qwen4-35B-A3B-NVFP4";
inline constexpr const char* kDevDrafterDir = "<models>/RadixArk-Qwen4-35B-A3B-Dflash2";
inline constexpr const char* kDevW4File = "<models>/w4-own-20261209-full/dense-nvfp4.safetensors";
#else
inline constexpr bool kDevFolders = false;
inline constexpr const char* kDevModelDir = "";
inline constexpr const char* kDevDrafterDir = "";
inline constexpr const char* kDevW4File = "";
#endif

// HYPERPAN_MODELS + sub, or the old folder when HYPERPAN_MODELS is not set (always the old one in a release build).
inline std::string dev_path(const char* sub, const char* old) {
    const char* root = kDevFolders ? std::getenv("HYPERPAN_MODELS") : nullptr;
    if (root == nullptr || *root == '\0') return old;
    std::string s(root);
    if (s.back() != '/' && s.back() != '\\') s += '/';
    return s + sub;
}
// HYPERPAN_MODEL_DIR: another checkpoint folder alone (e.g. NVIDIA's 4-shard copy), for A/B runs of tests and tools.
inline std::string dev_model_dir() {
    const char* dir = kDevFolders ? std::getenv("HYPERPAN_MODEL_DIR") : nullptr;
    return dir != nullptr && *dir != '\0' ? std::string(dir) : dev_path("qwen4-nvfp4", kDevModelDir);
}
inline std::string dev_drafter_dir() { return dev_path("dflash2", kDevDrafterDir); }
inline std::string dev_w4_file() { return dev_path("w4/dense-nvfp4.safetensors", kDevW4File); }
inline bool dev_from_env() { return dev_model_dir() != kDevModelDir; }

}  // namespace fp4::model
