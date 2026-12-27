#pragma once

#include "src/glimmer/engine/engine.h"
#include "src/glimmer/json.h"
#include <cupti.h>
#include <array>
#include <cstdio>
#include <iostream>
#include <thread>

namespace glimmer {
// Subscribe only during a warmed replay. The runtime callback cannot call CUDA.
struct ReplayTrace {
    std::thread::id caller = std::this_thread::get_id();
    std::array<std::array<char, 96>, 32> names{};
    int count = 0;
    CUpti_SubscriberHandle handle = nullptr;
    ~ReplayTrace() {
        if (handle)
            cuptiUnsubscribe(handle);
    }
    static void CUPTIAPI callback(void* user, CUpti_CallbackDomain domain, CUpti_CallbackId, const void* raw) {
        auto& trace = *static_cast<ReplayTrace*>(user);
        if (domain != CUPTI_CB_DOMAIN_RUNTIME_API || std::this_thread::get_id() != trace.caller)
            return;
        auto& data = *static_cast<const CUpti_CallbackData*>(raw);
        if (data.callbackSite == CUPTI_API_ENTER && trace.count < int(trace.names.size())) {
            auto& dst = trace.names[trace.count++];
            std::snprintf(dst.data(), dst.size(), "%s", data.functionName);
        }
    }
    void check_step(Engine& e, int token) {
        record([&] { e.run(0, 0, {&token, 1}); });
    }
    template <class F> void record(F run) {
        require(cuptiSubscribe(&handle, callback, this) == CUPTI_SUCCESS, "CUPTI subscribe failed");
        require(cuptiEnableDomain(1, handle, CUPTI_CB_DOMAIN_RUNTIME_API) == CUPTI_SUCCESS, "CUPTI enable failed");
        run();
        require(cuptiEnableDomain(0, handle, CUPTI_CB_DOMAIN_RUNTIME_API) == CUPTI_SUCCESS,
                "CUPTI disable failed");
        std::cout << "{\"replay_api\":[";
        for (int i = 0; i < count; ++i)
            std::cout << (i ? "," : "") << quote(names[i].data());
        std::cout << "]}\n";
        std::array<string_view, 4> expected = {"cudaMemcpyAsync", "cudaGraphLaunch", "cudaMemcpyAsync",
                                               "cudaStreamSynchronize"};
        require(count == int(expected.size()), "Unexpected API call in graph replay");
        for (int i = 0; i < count; ++i)
            require(string_view(names[i].data()).starts_with(expected[i]), "Unexpected graph replay API sequence");
    }
};
} // namespace glimmer
