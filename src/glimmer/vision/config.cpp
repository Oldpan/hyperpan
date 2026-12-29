#include "config.h"
#include "src/glimmer/json.h"

namespace glimmer::vision {
Config config(const fs::path& dir) {
    JsonFile cfg(dir / "config.json"), processor(dir / "processor_config.json");
    auto c = cfg.root(), v = c["vision_config"], t = c["text_config"], p = processor.root()["image_processor"];
    require(c["model_type"].as_string() == "muse_glimmer" &&
                v["model_type"].as_string() == "muse_glimmer_vision" &&
                v["num_hidden_layers"].as_int64() == depth && v["hidden_size"].as_int64() == width &&
                v["num_attention_heads"].as_int64() == heads && v["intermediate_size"].as_int64() == intermediate &&
                v["patch_size"].as_int64() == patch && v["patch_temporal"].as_int64() == temporal &&
                v["merge_size"].as_int64() == merge && v["pos_emb_height"].as_int64() == side &&
                v["pos_emb_width"].as_int64() == side && v["use_ij_pos_encoding"].as_bool() &&
                v["hidden_act"].as_string() == "gelu" && v["layer_types"].is_array() &&
                v["layer_types"].size() == depth &&
                v["rope_parameters"]["rope_theta"].as_double() == 10000 &&
                v["layer_norm_eps"].as_double() == 1e-5, "Unsupported Glimmer vision tower");
    require(c["image_token_id"].as_int64() == 200092 && c["video_token_id"].as_int64() == 200091 &&
                c["out_hidden_size"].as_int64() == shuffled && c["projector_hidden_size"].as_int64() == adapter &&
                c["projector_hidden_act"].as_string() == "gelu" && t["hidden_size"].as_int64() == output &&
                t["rms_norm_eps"].as_double() == 1e-5, "Unsupported Glimmer projector");
    require(p["image_processor_type"].as_string() == "MuseGlimmerImageProcessor" &&
                p["patch_size"].as_int64() == patch && p["temporal_patch_size"].as_int64() == temporal &&
                p["merge_size"].as_int64() == merge && p["resample"].as_int64() == 1 &&
                p["do_convert_rgb"].as_bool() && p["do_normalize"].as_bool() &&
                p["do_rescale"].as_bool() && p["do_resize"].as_bool() &&
                p["rescale_factor"].as_double() == 1. / 255 &&
                p["max_image_tokens"].as_int64() >= 1 && p["max_image_tokens"].as_int64() <= max_tokens,
            "Unsupported Glimmer image processor");
    for (auto name : {"image_mean", "image_std"}) {
        require(p[name].size() == 3, "Invalid RGB channel count");
        for (int i = 0; i < 3; ++i)
            require(p[name][i].as_double() == .5, "Unsupported RGB normalization");
    }
    Config out{int(c["image_token_id"].as_int64()), int(c["video_token_id"].as_int64()),
               int(p["max_image_tokens"].as_int64()), float(v["layer_norm_eps"].as_double()),
               float(t["rms_norm_eps"].as_double()), float(v["rope_parameters"]["rope_theta"].as_double())};
    for (int i = 0; i < depth; ++i) {
        auto type = v["layer_types"][i].as_string();
        out.full[i] = type == "full_attention";
        require(out.full[i] || type == "window_attention", "Invalid vision attention type");
    }
    return out;
}
} // namespace glimmer::vision
